//! Every array read the loft, smooth stack and section stack shaders make stays inside the array:
//! the clamps of the node data buffer (WGSL) are GPU safety only and must never change a value.
//!
//! The emitters write the same index expressions in every dialect (the WGSL reads are
//! `base + (index)` over the node's range, the HLSL reads `index` into the node's own arrays), and
//! every read carries the index range the emit proved for it. `HlslShader::try_transpile_checked`
//! writes each read as `ALICE_RD(array, index, lo, hi)`; compiled as C++
//! (`tests/common/hlsl_cpu_shim.h`) with a counting macro, the shader is run on dense points around
//! each scene and the reads outside their own proven range must be 0, while the count of reads is
//! not (a check that reads nothing proves nothing). An index that leaves its range is counted
//! whether or not it stays inside the array, so a clamp could not hide it.
//!
//! Author: Moroya Sakamoto
#![cfg(feature = "hlsl")]

mod common;

use alice_sdf::compiled::{HlslShader, HlslTranspileMode};
use alice_sdf::prelude::*;
use common::loft_stack_scenes::{
    contraction_budget, hard_union_operands, trees, union_of, CONTRACTION_BUDGET, SCENES,
    UNION_OFFSETS, UNION_SCENE,
};
use glam::Vec2;
use std::io::{Read, Write};
use std::path::Path;
use std::process::{Command, Stdio};

const SHIM: &str = include_str!("common/hlsl_cpu_shim.h");

const COUNTER: &str = r"
#include <cstdio>
static unsigned long alice_reads = 0;
static unsigned long alice_out_of_range = 0;
static unsigned long alice_wraps = 0;
static unsigned long alice_negative_wraps = 0;
static int alice_wrap_rem(int x, int m) { alice_wraps++; if (x < 0) { alice_negative_wraps++; } return x % m; }
static int alice_wrap_div(int x, int m) { alice_wraps++; if (x < 0) { alice_negative_wraps++; } return x / m; }
template <typename T> static T alice_rd(const T *a, long i, long lo, long hi) {
    alice_reads++;
    if (i < lo || i > hi) { alice_out_of_range++; i = i < lo ? lo : hi; }
    return a[i];
}
#define ALICE_RD(a, i, lo, hi) alice_rd(a, (long)(i), (long)(lo), (long)(hi))
";

const HOST_MAIN: &str = r#"
static bool read_exact(void *dst, unsigned long n) {
    char *p = (char *)dst; unsigned long have = 0;
    while (have < n) { long r = read(0, p + have, n - have); if (r <= 0) { return false; } have += (unsigned long)r; }
    return true;
}
int main() {
    ALICE_SDF_SET_BINARY_IO();
    unsigned int count = 0;
    if (!read_exact(&count, 4)) { return 2; }
    for (unsigned int i = 0; i < count; ++i) {
        float buf[3];
        if (!read_exact(buf, 12)) { return 3; }
        volatile float d = sdf_eval(float3(buf[0], buf[1], buf[2]));
        (void)d;
    }
    char line[64];
    int len = snprintf(line, sizeof line, "%lu %lu %lu %lu\n", alice_reads, alice_out_of_range, alice_wraps, alice_negative_wraps);
    if (write(1, line, (unsigned long)len) != len) { return 4; }
    return 0;
}
"#;

fn cxx() -> Option<String> {
    for cand in ["c++", "clang++", "g++"] {
        if Command::new(cand)
            .arg("--version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
        {
            return Some(cand.to_string());
        }
    }
    assert!(
        std::env::var_os("ALICE_SDF_REQUIRE_CXX").is_none(),
        "ALICE_SDF_REQUIRE_CXX is set but no C++ compiler was found"
    );
    eprintln!("skipping: no C++ compiler");
    None
}

/// The emitted integer wraps `(x + 4 * m) % m` and `(x + 4 * m) / m` rewritten to record a negative
/// operand: their stated bound (the curve code asks for no index below −4m), which makes `%` and `/`
/// mean the same in every dialect
fn counting_wraps(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    for line in src.lines() {
        let mut l = line.to_string();
        if let Some(at) = l.find(" + 4 * ") {
            let parts = l[..at].rfind('(').zip(l[at..].find(')').map(|c| at + c));
            if let Some((open, close)) = parts {
                let tail = l[close + 1..].trim_start().to_string();
                let f = match tail.chars().next() {
                    Some('%') => Some("alice_wrap_rem"),
                    Some('/') => Some("alice_wrap_div"),
                    _ => None,
                };
                if let Some(f) = f {
                    let m = tail[1..].trim_start();
                    let end = m
                        .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                        .unwrap_or(m.len());
                    l = format!(
                        "{}{f}({}, {}){}",
                        &l[..open],
                        &l[open + 1..close],
                        &m[..end],
                        &m[end..]
                    );
                }
            }
        }
        out.push_str(&l);
        out.push('\n');
    }
    out
}

/// (reads, out-of-range reads, wraps, wraps with a negative operand) of the scene's HLSL over the points
fn run(cxx: &str, dir: &Path, name: &str, node: &SdfNode, pts: &[Vec3]) -> (u64, u64, u64, u64) {
    let counted = counting_wraps(
        &HlslShader::try_transpile_checked(node, HlslTranspileMode::Hardcoded)
            .expect("the emit proves its reads")
            .source,
    );
    assert!(
        counted.contains("ALICE_RD("),
        "{name}: the emit has no checked read"
    );
    let cpp = dir.join(format!("{name}.cpp"));
    let bin = dir.join(name);
    std::fs::write(&cpp, format!("{SHIM}\n{COUNTER}\n{counted}\n{HOST_MAIN}")).expect("write");
    let out = Command::new(cxx)
        .args([
            "-std=c++17",
            "-O1",
            "-ffp-contract=off",
            "-fno-strict-aliasing",
            "-w",
        ])
        .arg(&cpp)
        .arg("-o")
        .arg(&bin)
        .output()
        .expect("compiler");
    assert!(
        out.status.success(),
        "{name}: C++ compile failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
            .lines()
            .take(15)
            .collect::<Vec<_>>()
            .join("\n")
    );
    let mut payload = (pts.len() as u32).to_ne_bytes().to_vec();
    for p in pts {
        for c in [p.x, p.y, p.z] {
            payload.extend_from_slice(&c.to_ne_bytes());
        }
    }
    let mut child = Command::new(&bin)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn");
    let mut stdin = child.stdin.take().expect("stdin");
    let writer = std::thread::spawn(move || stdin.write_all(&payload));
    let mut text = String::new();
    child
        .stdout
        .take()
        .expect("stdout")
        .read_to_string(&mut text)
        .expect("read");
    writer.join().expect("writer").expect("write");
    assert!(child.wait().expect("wait").success());
    let v: Vec<u64> = text
        .split_whitespace()
        .map(|x| x.parse().expect("a count"))
        .collect();
    (v[0], v[1], v[2], v[3])
}

fn circle(r: f32, c: Vec2, m: usize) -> Vec<Vec2> {
    (0..m)
        .map(|j| {
            let (s, co) = alice_det_math::sin_cos(std::f32::consts::TAU * j as f32 / m as f32);
            c + Vec2::new(co, s) * r
        })
        .collect()
}

fn scenes() -> Vec<(&'static str, SdfNode)> {
    let ellipse = |a: f32, b: f32| -> Vec<Vec2> {
        circle(1.0, Vec2::ZERO, 12)
            .iter()
            .map(|p| Vec2::new(a * p.x, b * p.y))
            .collect()
    };
    let levels: Vec<f32> = (0..8).map(|i| -0.35 + 0.1 * i as f32).collect();
    let smooth = SdfNode::smooth_section_stack(
        levels.clone(),
        levels
            .iter()
            .map(|&y| {
                if y < 0.0 {
                    vec![circle(0.3, Vec2::ZERO, 12)]
                } else {
                    vec![
                        circle(0.16, Vec2::new(-0.2, 0.0), 8),
                        circle(0.16, Vec2::new(0.2, 0.0), 8),
                    ]
                }
            })
            .collect(),
        0.01,
        0.1,
    )
    .expect("smooth stack");
    let stack = SdfNode::section_stack(
        vec![0.0, 0.2, 0.4, 0.6],
        [0.0f32, 0.2, 0.4, 0.6]
            .iter()
            .map(|&y| {
                vec![
                    circle(0.2 + 0.1 * y, Vec2::ZERO, 24),
                    circle(0.05, Vec2::new(0.05, 0.0), 8),
                ]
            })
            .collect(),
    )
    .expect("section stack");
    let curves = SdfNode::loft_curves_capped(
        vec![
            Vec3::ZERO,
            Vec3::new(0.03, 0.3, 0.0),
            Vec3::new(0.05, 0.6, 0.02),
            Vec3::new(0.04, 0.9, 0.0),
        ],
        Vec3::X,
        vec![
            ellipse(0.2, 0.12),
            ellipse(0.18, 0.13),
            ellipse(0.15, 0.1),
            ellipse(0.1, 0.08),
        ],
        [[0.1, 0.0, 0.0], [0.15, 0.06, -0.03]],
    )
    .expect("capped curve loft");
    let polar = SdfNode::loft_capped(
        vec![
            Vec3::ZERO,
            Vec3::new(0.02, 0.3, 0.0),
            Vec3::new(0.0, 0.6, 0.03),
        ],
        Vec3::Z,
        2,
        vec![
            vec![0.15, 0.01, 0.0, 0.01, 0.0],
            vec![0.17, 0.0, 0.01, 0.0, 0.0],
            vec![0.12, 0.0, 0.0, 0.0, 0.01],
        ],
        [0.08, 0.12],
    )
    .expect("capped polar loft");
    let mut all = vec![
        ("smooth_stack", smooth),
        ("section_stack", stack),
        ("curve_loft", curves),
        ("polar_loft", polar),
    ];
    // sizes whose reciprocals round: the gates must not pass by a lucky size
    all.extend(
        common::corpus::prime_sized()
            .into_iter()
            .filter(|(n, _)| !n.starts_with("polygon")),
    );
    all
}

/// Points out to beyond every end and far field: below and above the levels and the axis ends, on
/// and around the surface, and far away
fn points(n: usize) -> Vec<Vec3> {
    let mut s: u64 = 0x2EAD_5EE5;
    let mut r = move || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((s >> 40) as f32) / ((1u64 << 24) as f32)
    };
    (0..n)
        .map(|i| {
            let k = [0.6f32, 1.5, 6.0][i % 3];
            Vec3::new(
                (r() - 0.5) * 2.0 * k,
                (r() - 0.3) * 2.0 * k,
                (r() - 0.5) * 2.0 * k,
            )
        })
        .collect()
}

#[test]
fn every_array_read_is_inside_its_array() {
    let Some(cxx) = cxx() else { return };
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("shader_read_ranges");
    std::fs::create_dir_all(&dir).expect("scratch");
    let pts = points(30_000);
    for (name, node) in scenes() {
        let (reads, bad, wraps, negative) = run(&cxx, &dir, name, &node, &pts);
        assert!(
            reads > pts.len() as u64,
            "{name}: only {reads} array reads over {} points",
            pts.len()
        );
        assert_eq!(
            bad, 0,
            "{name}: {bad} of {reads} array reads outside the range the emit proved for them"
        );
        assert_eq!(
            negative, 0,
            "{name}: {negative} of {wraps} integer wraps with a negative operand"
        );
        // the section stack and the polar loft have no outline to wrap around
        if name != "section_stack" && name != "polar_loft" {
            assert!(
                wraps > 0,
                "{name}: no integer wrap ran: the bound is not checked"
            );
        }
    }
}

const VALUES_MAIN: &str = r"
static bool read_exact(void *dst, unsigned long n) {
    char *p = (char *)dst; unsigned long have = 0;
    while (have < n) { long r = read(0, p + have, n - have); if (r <= 0) { return false; } have += (unsigned long)r; }
    return true;
}
static bool write_exact(const void *src, unsigned long n) {
    const char *p = (const char *)src; unsigned long sent = 0;
    while (sent < n) { long r = write(1, p + sent, n - sent); if (r <= 0) { return false; } sent += (unsigned long)r; }
    return true;
}
int main() {
    ALICE_SDF_SET_BINARY_IO();
    unsigned int count = 0;
    if (!read_exact(&count, 4)) { return 2; }
    for (unsigned int i = 0; i < count; ++i) {
        float buf[3];
        if (!read_exact(buf, 12)) { return 3; }
        float d = sdf_eval(float3(buf[0], buf[1], buf[2]));
        if (!write_exact(&d, 4)) { return 4; }
    }
    return 0;
}
";

/// The scene's HLSL text compiled as C++ with `contract` (`off` / `fast`), its values at the points
/// The target of the contraction builds: on x86-64, `-march=x86-64-v3` (which has fused multiply-add),
/// so `-ffp-contract=fast` fuses on every image. Without it the compiler's default target decides:
/// Ubuntu 24.04's gcc targets x86-64 without FMA (the gap was 0), Ubuntu 26.04's fused (a gap of
/// 2.28e-7 on `big_smooth_stack`). aarch64 has fused multiply-add in its base set and needs no flag
const FUSING_TARGET: &[&str] = if cfg!(target_arch = "x86_64") {
    &["-march=x86-64-v3"]
} else {
    &[]
};

fn values(
    cxx: &str,
    dir: &Path,
    name: &str,
    node: &SdfNode,
    pts: &[Vec3],
    contract: &str,
) -> Vec<f32> {
    let emit = HlslShader::try_transpile(node, HlslTranspileMode::Hardcoded)
        .expect("the emit proves its reads")
        .source;
    let cpp = dir.join(format!("{name}_{contract}.cpp"));
    let bin = dir.join(format!("{name}_{contract}"));
    std::fs::write(&cpp, format!("{SHIM}\n{emit}\n{VALUES_MAIN}")).expect("write");
    let out = Command::new(cxx)
        .args([
            "-std=c++17",
            "-O2",
            &format!("-ffp-contract={contract}"),
            "-fno-strict-aliasing",
            "-w",
        ])
        .args(FUSING_TARGET)
        .arg(&cpp)
        .arg("-o")
        .arg(&bin)
        .output()
        .expect("compiler");
    assert!(
        out.status.success(),
        "{name}: C++ compile failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
            .lines()
            .take(15)
            .collect::<Vec<_>>()
            .join("\n")
    );
    let mut payload = (pts.len() as u32).to_ne_bytes().to_vec();
    for p in pts {
        for c in [p.x, p.y, p.z] {
            payload.extend_from_slice(&c.to_ne_bytes());
        }
    }
    let mut child = Command::new(&bin)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn");
    let mut stdin = child.stdin.take().expect("stdin");
    let writer = std::thread::spawn(move || stdin.write_all(&payload));
    let mut raw = Vec::new();
    child
        .stdout
        .take()
        .expect("stdout")
        .read_to_end(&mut raw)
        .expect("read");
    writer.join().expect("writer").expect("write");
    assert!(child.wait().expect("wait").success());
    assert_eq!(raw.len(), pts.len() * 4);
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_ne_bytes(*c))
        .collect()
}

/// The contraction budget (`tests/common/loft_stack_scenes.rs`) is the gap measured here times 4:
/// the same text compiled with `-ffp-contract=fast` and `off` on dense points around each scene
/// differs, relative to `max(1, |cpu|)`, by at most a quarter of the pinned budget. MEASURED, not
/// derived; a change of the laws or the compiler that widens the gap past the budget turns red
#[test]
fn the_contraction_gap_is_inside_its_budget() {
    let Some(cxx) = cxx() else { return };
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("shader_contraction_gap");
    std::fs::create_dir_all(&dir).expect("scratch");
    let pts = points(20_000);
    let mut differing = 0usize;
    let mut gaps = Vec::new();
    for (name, node) in trees() {
        let off = values(&cxx, &dir, name, &node, &pts, "off");
        let fast = values(&cxx, &dir, name, &node, &pts, "fast");
        let mut gap = 0.0f32;
        for (p, (a, b)) in pts.iter().zip(off.iter().zip(&fast)) {
            let c = eval(&node, *p);
            assert!(
                a.is_finite() && b.is_finite(),
                "{name}: non-finite at {p:?}"
            );
            gap = gap.max((a - b).abs() / c.abs().max(1.0));
            differing += usize::from(a.to_bits() != b.to_bits());
        }
        if name == UNION_SCENE {
            // the scene measured is the hard union the budget derivation assumes
            assert_eq!(
                hard_union_operands(&node).len(),
                UNION_OFFSETS.len(),
                "{name} is not a hard union of its parts"
            );
        }
        let budget = contraction_budget(name);
        println!(
            "{name}: measured contraction gap {gap:e}, budget {budget:e} (x4 would be {:e})",
            4.0 * gap
        );
        gaps.push((name, gap, budget));
    }
    // aarch64 has fused multiply-add in its base instruction set and x86-64 builds with
    // `FUSING_TARGET`, so on both the fast build fuses and some value differs
    if cfg!(any(target_arch = "aarch64", target_arch = "x86_64")) {
        assert!(
            differing > 0,
            "no value differed between the two contractions (the measurement measured nothing)"
        );
    }
    for (name, gap, budget) in gaps {
        assert!(
            gap * 4.0 <= budget,
            "{name}: the contraction gap {gap:e} times 4 is past the budget {budget:e}"
        );
    }
}

/// The union scene's budget covers every part's: `all` holds each part, and its gap at a point is the
/// gap of whichever part wins there, so a budget below a part's turns red when a part's far field
/// changes which part wins (bba272ac's far hull moved points of `lofts` into the lead of `all`).
/// Every other scene of `trees()` (named by `SCENES`, which `trees()` builds from) has a measured
/// budget, and the union is the only scene without one
#[test]
fn the_union_budget_covers_every_part() {
    let names: Vec<&str> = SCENES.to_vec();
    let parts: Vec<&str> = names
        .iter()
        .copied()
        .filter(|n| *n != UNION_SCENE)
        .collect();
    assert!(
        names.contains(&UNION_SCENE),
        "no union scene among {names:?}"
    );
    assert!(!parts.is_empty(), "no part compared");
    assert_eq!(
        parts,
        CONTRACTION_BUDGET
            .iter()
            .map(|(n, _)| *n)
            .collect::<Vec<_>>(),
        "every part, and only the parts, carries a measured budget"
    );
    let all = contraction_budget(UNION_SCENE);
    for p in &parts {
        assert!(
            all >= contraction_budget(p),
            "the union budget {all:e} is below {p}'s {:e}",
            contraction_budget(p)
        );
    }
    // the derivation holds for a hard union only: the parts of the union are the budgeted parts,
    // and the union built from them is a chain of plain unions whose operands are exactly the parts,
    // each moved by its offset (stand-in spheres, radius = index + 1, so no scene is built)
    assert_eq!(
        UNION_OFFSETS.iter().map(|(n, _)| *n).collect::<Vec<_>>(),
        parts,
        "the union is made of exactly the budgeted parts"
    );
    let stand_ins: Vec<(SdfNode, [f32; 3])> = UNION_OFFSETS
        .iter()
        .enumerate()
        .map(|(i, (_, o))| (SdfNode::sphere(i as f32 + 1.0), *o))
        .collect();
    let union = union_of(stand_ins);
    let ops = hard_union_operands(&union);
    assert_eq!(
        ops.len(),
        parts.len(),
        "a hard union of every part: {union:?}"
    );
    for (i, (op, (_, o))) in ops.iter().zip(UNION_OFFSETS).enumerate() {
        let (child, off) = match op {
            SdfNode::Translate { child, offset } => (child.as_ref(), offset.to_array()),
            other => (*other, [0.0; 3]),
        };
        assert!(
            matches!(child, SdfNode::Sphere { radius } if *radius == i as f32 + 1.0) && off == *o,
            "operand {i} is part {i} moved by {o:?}: {op:?}"
        );
    }
}
