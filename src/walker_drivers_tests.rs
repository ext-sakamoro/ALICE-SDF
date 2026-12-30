//! Each tree walker has two drivers that apply the same per-node code: native recursion for the
//! first levels and a work-stack loop past them. These tests run every walker with the loop alone
//! (`native_levels = 0`), recursion alone (`u32::MAX`; the slope bound of a node with three children
//! is the loop's there too, and has a test of its own) and the shipped limit, over the shared
//! corpus, the variants it leaves out, random trees and chains deeper than the limit, and require
//! the results to be identical (bounds and distances bitwise, bytecode field by field). Nothing
//! compared fails.
//!
//! Author: Moroya Sakamoto

// ALLOW-DEAD: the shared test corpus file, of which this test calls only corpus()
#[allow(dead_code, unused_imports, clippy::all, clippy::pedantic)]
#[path = "../tests/common/corpus.rs"]
mod corpus;

use crate::compiled::{
    compile_with_native_levels, depths_rec, COMPILE_NATIVE_LEVELS, DEPTHS_NATIVE_LEVELS,
};
use crate::eval::{eval_rec, EVAL_NATIVE_LEVELS};
use crate::interval::{lipschitz_rec, LIPSCHITZ_NATIVE_LEVELS};
use crate::operations::{
    AddByPlaceData, BranchCleft, BranchFade, BranchJoin, BranchJoinLaw, BranchSide, BranchSwell,
    Fade, FadeOf,
};
use crate::SdfNode;
use glam::{Quat, Vec3};

/// A deterministic random tree: binary operations, transforms and modifiers over leaves, `depth`
/// levels at most (the generator leans left or right per tree, so both spines get deep)
fn random_tree(seed: &mut u64, depth: u32) -> SdfNode {
    let mut next = |n: u64| {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*seed >> 33) % n
    };
    fn build(next: &mut dyn FnMut(u64) -> u64, depth: u32) -> SdfNode {
        let f = |v: u64| v as f32 * 0.1 + 0.2;
        if depth == 0 {
            return match next(3) {
                0 => SdfNode::sphere(f(next(10))),
                1 => SdfNode::box3d(f(next(10)), f(next(10)), f(next(10))),
                _ => SdfNode::rounded_box(f(next(10)), f(next(10)), f(next(10)), 0.05),
            };
        }
        // the main child carries the depth; the side child is a shallow subtree
        let side = (depth / 8).min(6);
        match next(9) {
            0 => build(next, depth - 1).union(build(next, side)),
            1 => build(next, side).smooth_union(build(next, depth - 1), 0.3),
            2 => build(next, depth - 1).subtract(build(next, side)),
            3 => build(next, depth - 1).chamfer_union(build(next, side), 0.1),
            4 => build(next, side).morph(build(next, depth - 1), 0.3),
            5 => build(next, depth - 1).translate(f(next(10)), -f(next(10)), 0.5),
            6 => build(next, depth - 1).rotate(Quat::from_rotation_y(f(next(10)))),
            7 => build(next, depth - 1).scale(1.0 + f(next(5))),
            _ => build(next, depth - 1).round(0.05),
        }
    }
    build(&mut next, depth)
}

/// Depth of a tree built from the generator's node kinds (a leaf is 1; other kinds count 1)
fn tree_depth(node: &SdfNode) -> u32 {
    match node {
        SdfNode::Union { a, b }
        | SdfNode::Subtraction { a, b }
        | SdfNode::SmoothUnion { a, b, .. }
        | SdfNode::ChamferUnion { a, b, .. }
        | SdfNode::Morph { a, b, .. } => 1 + tree_depth(a).max(tree_depth(b)),
        SdfNode::Translate { child, .. }
        | SdfNode::Rotate { child, .. }
        | SdfNode::Scale { child, .. }
        | SdfNode::Round { child, .. } => 1 + tree_depth(child),
        _ => 1,
    }
}

fn sphere_chain(depth: usize) -> SdfNode {
    let mut result = SdfNode::sphere(1.0);
    for i in 1..=depth {
        result = result.smooth_union(
            SdfNode::sphere(1.0).translate(i as f32 * 1.5, 0.0, 0.0),
            0.5,
        );
    }
    result
}

fn trees() -> Vec<(String, SdfNode)> {
    let mut v: Vec<(String, SdfNode)> = corpus::corpus()
        .into_iter()
        .map(|(n, t)| (n.to_owned(), t))
        .collect();
    v.push((
        "triangle".into(),
        SdfNode::triangle(
            Vec3::new(-0.5, 0.0, 0.0),
            Vec3::new(0.5, 0.0, 0.0),
            Vec3::new(0.0, 0.6, 0.2),
        ),
    ));
    v.push((
        "twist_of_box".into(),
        SdfNode::box3d(0.4, 0.8, 0.3).twist(1.5),
    ));
    let mut seed = 0x2961_u64;
    for i in 0..40 {
        v.push((format!("random_{i}"), random_tree(&mut seed, 40 + 8 * i)));
    }
    v.push(("chain_300".into(), sphere_chain(300)));
    v
}

/// Large enough for recursion alone on every tree here
const THREAD_BYTES: usize = 512 * 1024 * 1024;

#[test]
fn every_walker_agrees_between_its_drivers() {
    let (compared, deep) = std::thread::Builder::new()
        .stack_size(THREAD_BYTES)
        .spawn(|| {
            let points = [
                Vec3::ZERO,
                Vec3::new(0.3, -0.2, 0.1),
                Vec3::new(2.0, 1.0, -1.5),
                Vec3::new(-5.0, 4.0, 3.0),
            ];
            let (mut compared, mut deep) = (0usize, 0usize);
            for (name, t) in trees() {
                let limits = [0, u32::MAX];
                let l: Vec<u32> = limits
                    .iter()
                    .map(|&k| lipschitz_rec(&t, 0, k).to_bits())
                    .collect();
                assert_eq!(l[0], l[1], "{name}: lipschitz, loop vs recursion");
                assert_eq!(
                    lipschitz_rec(&t, 0, LIPSCHITZ_NATIVE_LEVELS).to_bits(),
                    l[1],
                    "{name}: lipschitz, shipped limit"
                );
                let d0 = depths_rec(&t, 0, 0);
                assert_eq!(d0, depths_rec(&t, 0, u32::MAX), "{name}: stack depths");
                assert_eq!(
                    d0,
                    depths_rec(&t, 0, DEPTHS_NATIVE_LEVELS),
                    "{name}: stack depths, shipped limit"
                );
                let c: Vec<String> = [0, u32::MAX, COMPILE_NATIVE_LEVELS]
                    .iter()
                    .map(|&k| {
                        let (inst, aux, n, refused) = compile_with_native_levels(&t, k);
                        let aux: Vec<u32> = aux.iter().map(|f| f.to_bits()).collect();
                        format!("{inst:?}|{aux:?}|{n}|{refused:?}")
                    })
                    .collect();
                assert_eq!(c[0], c[1], "{name}: bytecode, loop vs recursion");
                assert_eq!(c[2], c[1], "{name}: bytecode, shipped limit");
                for &p in &points {
                    let e0 = eval_rec(&t, p, 0, 0).to_bits();
                    assert_eq!(
                        e0,
                        eval_rec(&t, p, 0, u32::MAX).to_bits(),
                        "{name} at {p}: eval"
                    );
                    assert_eq!(
                        e0,
                        eval_rec(&t, p, 0, EVAL_NATIVE_LEVELS).to_bits(),
                        "{name} at {p}: eval, shipped limit"
                    );
                }
                if tree_depth(&t) > EVAL_NATIVE_LEVELS.max(COMPILE_NATIVE_LEVELS) {
                    deep += 1;
                }
                compared += 1;
            }
            (compared, deep)
        })
        .expect("spawn")
        .join()
        .expect("the thread finished");
    assert!(compared > 200, "{compared} trees compared");
    // the handoff from recursion to the loop is exercised: trees deeper than the shipped limit
    assert!(deep > 10, "{deep} trees deeper than the native levels");
}

/// Past its native levels each walker hands the rest of the tree to its loop: a chain far deeper
/// than the limit runs on a thread with room for only the native levels (512 B each, the frame
/// budget) on top of a base, so a driver that kept recursing would run past the end of that stack
/// (the process stops with a stack overflow, the test run fails)
#[test]
fn past_the_native_levels_each_walker_hands_off_to_its_loop() {
    const BASE_BYTES: usize = 128 * 1024;
    const FRAME_BUDGET_BYTES: usize = 512;
    const DEPTH: usize = 2048;
    let tight = |levels: u32| BASE_BYTES + levels as usize * FRAME_BUDGET_BYTES;
    let run = |levels: u32, f: fn(&SdfNode) -> u64| -> u64 {
        let tree = sphere_chain(DEPTH);
        std::thread::Builder::new()
            .stack_size(tight(levels))
            .spawn(move || {
                let r = f(&tree);
                // dropping a deep tree recurses: keep it out of the measured stack
                std::mem::forget(tree);
                r
            })
            .expect("spawn")
            .join()
            .expect("the walker finished within the native levels' stack")
    };
    let e = run(EVAL_NATIVE_LEVELS, |t| {
        u64::from(eval_rec(t, Vec3::ZERO, 0, EVAL_NATIVE_LEVELS).to_bits())
    });
    let l = run(LIPSCHITZ_NATIVE_LEVELS, |t| {
        u64::from(lipschitz_rec(t, 0, LIPSCHITZ_NATIVE_LEVELS).to_bits())
    });
    let d = run(DEPTHS_NATIVE_LEVELS, |t| {
        depths_rec(t, 0, DEPTHS_NATIVE_LEVELS).0 as u64
    });
    let c = run(COMPILE_NATIVE_LEVELS, |t| {
        compile_with_native_levels(t, COMPILE_NATIVE_LEVELS).0.len() as u64
    });
    // the walks finished with real results (not vacuous)
    assert!(
        f32::from_bits(e as u32) < 0.0,
        "eval at the deepest sphere's centre: {}",
        f32::from_bits(e as u32)
    );
    assert!(
        f32::from_bits(l as u32) >= 1.0,
        "lipschitz bound {}",
        f32::from_bits(l as u32)
    );
    assert!(d >= 2, "value depth {d}");
    assert!(c as usize > 3 * DEPTH, "{c} instructions");
}

/// What a tree deeper than a walker's native levels gets: the same result, from the loop (no
/// error, no refusal). For each walker, chains exactly K and K + 1 levels deep (K its shipped
/// native levels: at K the deepest node is still reached by recursion, at K + 1 it is the first
/// handed to the loop) give bitwise the same result with the shipped K, the loop alone and
/// recursion alone, and the bytecode compiler does not refuse them
#[test]
fn at_the_native_levels_and_one_past_each_walker_gives_the_same_result() {
    /// `n` smooth unions over a gyroid: the deepest node is the gyroid, whose bound is not 1
    /// (the spheres' and the unions' are), so the part handed to the loop changes the result
    fn gyroid_chain(n: usize) -> SdfNode {
        let mut result = SdfNode::gyroid(1.0, 0.1);
        for i in 1..=n {
            result = result.smooth_union(
                SdfNode::sphere(1.0).translate(i as f32 * 1.5, 0.0, 0.0),
                0.5,
            );
        }
        result
    }
    /// the shortest such chain `depth` levels deep
    fn chain_of_depth(depth: u32) -> SdfNode {
        let n = (0..4 * depth as usize)
            .find(|&n| tree_depth(&gyroid_chain(n)) == depth)
            .expect("a chain of that depth");
        gyroid_chain(n)
    }
    let checked = std::thread::Builder::new()
        .stack_size(THREAD_BYTES)
        .spawn(|| {
            let mut checked = 0usize;
            for k in [
                EVAL_NATIVE_LEVELS,
                COMPILE_NATIVE_LEVELS,
                DEPTHS_NATIVE_LEVELS,
                LIPSCHITZ_NATIVE_LEVELS,
            ] {
                for depth in [k, k + 1] {
                    let t = chain_of_depth(depth);
                    assert_eq!(tree_depth(&t), depth);
                    let p = Vec3::new(0.3, -0.2, 0.1);
                    let e: Vec<u32> = [0, EVAL_NATIVE_LEVELS, u32::MAX]
                        .iter()
                        .map(|&l| eval_rec(&t, p, 0, l).to_bits())
                        .collect();
                    assert!(e[0] == e[1] && e[1] == e[2], "eval at depth {depth}: {e:?}");
                    let b: Vec<u32> = [0, LIPSCHITZ_NATIVE_LEVELS, u32::MAX]
                        .iter()
                        .map(|&l| lipschitz_rec(&t, 0, l).to_bits())
                        .collect();
                    assert!(
                        b[0] == b[1] && b[1] == b[2],
                        "bound at depth {depth}: {b:?}"
                    );
                    // the gyroid at the bottom sets it: a loop that lost the deepest node gives 1
                    assert!(
                        f32::from_bits(b[2]) > 1.0,
                        "bound at depth {depth}: {}",
                        f32::from_bits(b[2])
                    );
                    let d: Vec<(usize, usize)> = [0, DEPTHS_NATIVE_LEVELS, u32::MAX]
                        .iter()
                        .map(|&l| depths_rec(&t, 0, l))
                        .collect();
                    assert!(
                        d[0] == d[1] && d[1] == d[2],
                        "depths at depth {depth}: {d:?}"
                    );
                    let c: Vec<String> = [0, COMPILE_NATIVE_LEVELS, u32::MAX]
                        .iter()
                        .map(|&l| {
                            let (inst, aux, n, refused) = compile_with_native_levels(&t, l);
                            assert!(refused.is_none(), "depth {depth}: refused {refused:?}");
                            let aux: Vec<u32> = aux.iter().map(|f| f.to_bits()).collect();
                            format!("{inst:?}|{aux:?}|{n}")
                        })
                        .collect();
                    assert!(c[0] == c[1] && c[1] == c[2], "bytecode at depth {depth}");
                    checked += 1;
                }
            }
            checked
        })
        .expect("spawn")
        .join()
        .expect("the thread finished");
    assert_eq!(checked, 8, "two depths for each of the four walkers");
}

/// The slope bound of a join of three, by the formula at the head of `operations/branch_join.rs`
/// written out again from the parameters: `trunk`, `left`, `right` are the children's bounds
fn join_bound_by_hand(data: &BranchJoin, trunk: f64, branches: [f64; 2]) -> f64 {
    // the steepest place of `3x² − 2x³` is 3/2, over the length of the fade
    let fade = |f: BranchFade| 1.5 / (f64::from(f.to) - f64::from(f.from)).abs();
    let (mut joined, mut swells) = (0.0_f64, 0.0_f64);
    for (s, branch) in data.sides.iter().zip(branches) {
        let steeper = if trunk > branch { trunk } else { branch };
        let width = f64::from(s.width) * (fade(s.fade) + f64::from(s.cut) * fade(s.front));
        let one = steeper + width / 6.0;
        joined = if one > joined { one } else { joined };
        let w = &s.swell;
        // 32/(6√3), the steepest place of `16 x²(1 − x)²`, rounded up
        swells += f64::from(w.amount)
            * (3.0793 / f64::from(w.reach) * (trunk + branch)
                + 1.5 / f64::from(w.skin) * steeper
                + fade(w.turned)
                + fade(w.fade));
    }
    let c = &data.cleft;
    let width = f64::from(c.width) * ((trunk + joined) / f64::from(c.full) + fade(c.fade));
    joined + width / 6.0 + swells
}

/// The bound of a node with three children is its law on the children's own bounds, each in its
/// place: the three differ, the sides differ, and every exchange of two gives another number. At the
/// root, under chains on both sides of the native levels, as an operand and as the trunk of another
/// join, by every driver.
#[test]
fn a_join_of_three_takes_each_childs_bound_in_its_place() {
    let span = |from: f32, to: f32| BranchFade { from, to };
    let side = |x: f32, width: f32, amount: f32| BranchSide {
        point: Vec3::new(x, 0.0, 0.0),
        width,
        extra: 0.0,
        fade: span(0.5, 1.0),
        forward: Vec3::Z,
        front: span(0.0, 0.3),
        cut: 0.5,
        swell: BranchSwell {
            amount,
            reach: 0.2,
            skin: 0.2,
            towards: Vec3::Y,
            turned: span(-0.1, 0.1),
            fade: span(0.5, 1.0),
        },
    };
    let data = BranchJoin {
        sides: [side(0.3, 0.1, 0.01), side(-0.3, 0.2, 0.03)],
        cleft: BranchCleft {
            width: 0.1,
            extra: 0.0,
            full: 0.05,
            soften: 0.001,
            turn: 0.5,
            meet: 0.05,
            fade: span(0.3, 0.6),
        },
    };
    let law = BranchJoinLaw::new(data.clone()).expect("a join in range");
    // 1 + amount · 1.5/0.8
    let child = |amount: f32| {
        SdfNode::sphere(0.4)
            .add_by_place(AddByPlaceData {
                amount,
                fades: vec![Fade {
                    of: FadeOf::Distance { point: Vec3::ZERO },
                    from: 1.0,
                    to: 0.2,
                }],
                other: None,
            })
            .expect("a value in range")
    };
    let children = [child(0.4), child(1.6), child(0.8)];
    let drivers = [0, LIPSCHITZ_NATIVE_LEVELS, u32::MAX];
    let [t, l, r] = [0, 1, 2].map(|i| lipschitz_rec(&children[i], 0, LIPSCHITZ_NATIVE_LEVELS));
    for (got, want) in [(t, 1.75), (l, 4.0), (r, 2.5)] {
        assert!((got - want).abs() < 1e-5, "a child's bound {got}, {want}");
    }
    let want = law.slope(t, [l, r]);
    let hand = join_bound_by_hand(&data, t.into(), [l.into(), r.into()]);
    // the bound is that number rounded up; 1/length and 1/reach are held in f32
    assert!(
        (f64::from(want) - hand).abs() <= 4.0 * f64::from(f32::EPSILON) * hand,
        "bound {want}, by hand {hand}"
    );
    for (name, other) in [
        ("trunk and left", law.slope(l, [t, r])),
        ("trunk and right", law.slope(r, [l, t])),
        ("left and right", law.slope(t, [r, l])),
        ("all, one way", law.slope(l, [r, t])),
        ("all, the other way", law.slope(r, [t, l])),
    ] {
        assert!(
            (other - want).abs() > 1e-3 * want,
            "{name} exchanged: {other}, {want}"
        );
    }

    let [trunk, left, right] = children;
    let join = |trunk: SdfNode| {
        SdfNode::branch_join(trunk, left.clone(), right.clone(), data.clone()).expect("a join")
    };
    let under = |mut n: SdfNode, levels: u32| {
        for _ in 0..levels {
            n = n.translate(0.25, 0.0, 0.0);
        }
        n
    };
    let one = join(trunk);
    let two = law.slope(want, [l, r]);
    let mut compared = 0;
    for (name, tree, want) in [
        ("at the root", one.clone(), want),
        ("under 3 shifts", under(one.clone(), 3), want),
        (
            "at the native limit",
            under(one.clone(), LIPSCHITZ_NATIVE_LEVELS),
            want,
        ),
        (
            "past the native limit",
            under(one.clone(), LIPSCHITZ_NATIVE_LEVELS + 50),
            want,
        ),
        (
            "second operand of a union",
            SdfNode::sphere(1.0).union(one.clone()),
            want,
        ),
        ("trunk of another join", join(under(one, 3)), two),
    ] {
        for k in drivers {
            assert_eq!(
                lipschitz_rec(&tree, 0, k).to_bits(),
                want.to_bits(),
                "{name}, native levels {k}"
            );
            compared += 1;
        }
    }
    assert_eq!(compared, 18);
}
