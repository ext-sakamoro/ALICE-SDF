//! The ASPL plane record sidecar against a second reader. `tests/oracles/aspl_count.py` shares no code with the crate
//! and is written from the format text, except for what that text names without defining (its docstring lists them). The crate builds records on synthetic scenes and writes them; the script reads the
//! file, and every sheet, cell, split and leaf it finds must be the one the crate held in memory. The two must also
//! agree on which damaged copies of a file are refused. Plane values are not compared here: the codes are.

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::path::PathBuf;
use std::process::Command;

use alice_sdf::provenance::{Provenance, StoredForm};
use alice_sdf::sheet_field::build::{level_from_fn, sheet};
use alice_sdf::sheet_field::kink::KinkSheet;
use alice_sdf::sheet_field::kink_build::SheetGeom;
use alice_sdf::sheet_field::plane_cell::{
    build_cell_counted, Combine, Face, RimSeg, RimSide, D_MAX,
};
use alice_sdf::sheet_field::plane_file::{
    sheet_cells, write_aspl, AsplBrick, AsplFile, AsplSheet, CellTree, LeafCodes,
};
use glam::{DVec3, Vec3};

/// The level's cell size in the sheet scenes.
const H: f32 = 0.3;

/// Vertices, triangles and rim edges of a sheet.
type Mesh = (Vec<DVec3>, Vec<[u32; 3]>, Vec<[u32; 2]>);
/// A quad's corners in order and the side its normal is on.
type Quad = ([DVec3; 4], DVec3);

const fn p(x: f64, y: f64, z: f64) -> DVec3 {
    DVec3::new(x, y, z)
}

/// sin and cos through the crate's deterministic f32 functions (the same bits on every platform)
fn sin_cos(x: f64) -> (f64, f64) {
    let (s, c) = alice_det_math::sin_cos(x as f32);
    (f64::from(s), f64::from(c))
}

/// The quads as a welded mesh; its rim is the edges of exactly one triangle.
fn mesh(quads: &[Quad]) -> Mesh {
    let (mut v, mut f): (Vec<DVec3>, Vec<[u32; 3]>) = (Vec::new(), Vec::new());
    for (corners, n) in quads {
        let i = corners.map(|c| {
            let at = v.iter().position(|w| (*w - c).length() < 1e-9);
            at.unwrap_or_else(|| {
                v.push(c);
                v.len() - 1
            }) as u32
        });
        let turn = (corners[1] - corners[0]).cross(corners[2] - corners[0]);
        if turn.dot(*n) > 0.0 {
            f.extend([[i[0], i[1], i[2]], [i[0], i[2], i[3]]]);
        } else {
            f.extend([[i[0], i[2], i[1]], [i[0], i[3], i[2]]]);
        }
    }
    let edges: Vec<[u32; 2]> = f
        .iter()
        .flat_map(|t| [[t[0], t[1]], [t[1], t[2]], [t[2], t[0]]])
        .collect();
    let rim = edges
        .iter()
        .filter(|e| {
            edges
                .iter()
                .filter(|g| *g == *e || **g == [e[1], e[0]])
                .count()
                == 1
        })
        .copied()
        .collect();
    (v, f, rim)
}

/// The quads with every normal turned round.
fn flipped(quads: &[Quad]) -> Vec<Quad> {
    quads.iter().map(|&(c, n)| (c, -n)).collect()
}

/// The quads with the axes moved on by `k` (x to y to z to x).
fn turned(quads: &[Quad], k: usize) -> Vec<Quad> {
    let t = |q: DVec3| (0..k).fold(q, |q, _| p(q.z, q.x, q.y));
    quads.iter().map(|&(c, n)| (c.map(t), t(n))).collect()
}

/// A strip along x over the profile `(y, z)`.
fn strip(profile: &[(f64, f64)]) -> Vec<Quad> {
    profile
        .windows(2)
        .map(|w| {
            let ((a, b), (c, d)) = (w[0], w[1]);
            let corners = [p(0.0, a, b), p(1.0, a, b), p(1.0, c, d), p(0.0, c, d)];
            (corners, p(0.0, b - d, c - a))
        })
        .collect()
}

/// Three faces meeting at the origin, all convex or all concave.
fn corner() -> Vec<Quad> {
    let o = DVec3::ZERO;
    vec![
        (
            [o, p(1.0, 0.0, 0.0), p(1.0, 1.0, 0.0), p(0.0, 1.0, 0.0)],
            DVec3::NEG_Z,
        ),
        (
            [o, p(0.0, 1.0, 0.0), p(0.0, 1.0, 1.0), p(0.0, 0.0, 1.0)],
            DVec3::NEG_X,
        ),
        (
            [o, p(1.0, 0.0, 0.0), p(1.0, 0.0, 1.0), p(0.0, 0.0, 1.0)],
            DVec3::NEG_Y,
        ),
    ]
}

/// The surface of max(z, min(x, y)): two convex edges and a concave one meet at the origin. The floor comes first or
/// last (`floor_last`), which changes the order the planes are stored in.
fn mixed_corner(floor_last: bool) -> Vec<Quad> {
    let o = DVec3::ZERO;
    let floor = |x: f64, y: f64| {
        let c = [
            p(x, y, 0.0),
            p(x + 1.0, y, 0.0),
            p(x + 1.0, y + 1.0, 0.0),
            p(x, y + 1.0, 0.0),
        ];
        (c, DVec3::Z)
    };
    let mut q = vec![floor(-1.0, -1.0), floor(0.0, -1.0), floor(-1.0, 0.0)];
    let walls = [
        (
            [o, p(0.0, 1.0, 0.0), p(0.0, 1.0, -1.0), p(0.0, 0.0, -1.0)],
            DVec3::X,
        ),
        (
            [o, p(1.0, 0.0, 0.0), p(1.0, 0.0, -1.0), p(0.0, 0.0, -1.0)],
            DVec3::Y,
        ),
    ];
    if floor_last {
        q.splice(0..0, walls);
    } else {
        // one wall on each side of the floor puts the floor's plane in the middle
        q.insert(0, walls[0]);
        q.push(walls[1]);
    }
    q
}

/// The sheet's records through the production path (level index, record cells, build).
fn sheet_records(name: &str, quads: &[Quad]) -> AsplSheet {
    let (v, f, rim) = mesh(quads);
    let geom = SheetGeom {
        verts: &v,
        faces: &f,
        rim: &rim,
        slab: 2.0 * f64::from(H),
        uv: None,
        nrm: None,
    };
    let ks = KinkSheet::from_geom(&geom);
    let tris: Vec<u32> = (0..f.len() as u32).collect();
    let segs: Vec<u32> = (0..rim.len() as u32).collect();
    let lv = level_from_fn(
        Vec3::new(-1.213, -1.221, -1.207),
        H,
        [2, 2, 2],
        |_c, _e| true,
        |x| {
            let (s, db, _) = ks.eval_all(x.as_dvec3(), &tris, &segs).expect("faces");
            vec![s as f32, db as f32]
        },
    )
    .expect("level");
    let sh = sheet(vec![lv]).expect("sheet");
    let (cells, _) = sheet_cells(&geom, &sh, 0.01).expect("cells");
    AsplSheet::from_cells(&sh, &cells).unwrap_or_else(|e| panic!("{name}: {}", e.message()))
}

/// A square of two faces at height `z` over the unit cell and past it.
fn layer(z: f64) -> Vec<Face> {
    let q = [
        p(-1.0, -1.0, z),
        p(2.0, -1.0, z),
        p(2.0, 2.0, z),
        p(-1.0, 2.0, z),
    ];
    vec![Face::new(q[0], q[1], q[2]), Face::new(q[0], q[2], q[3])]
}

/// The built tree of the unit cell.
fn unit_cell(name: &str, faces: &[Face], rim: &[RimSeg]) -> CellTree {
    let (lo, hi) = (DVec3::ZERO, DVec3::ONE);
    let (b, _) = build_cell_counted(faces, rim, lo, hi, 0, D_MAX);
    match CellTree::from_built(&b, lo, hi) {
        Ok(Some(t)) => t,
        other => panic!("{name}: {other:?}"),
    }
}

/// Two layers facing the same way, on the two sides of the first split plane of depth `k`: the tree splits to `k`. They
/// are z/2 apart, 0.0078 at depth 6: past twice the largest margin (0.0025), so no cell reads them as one plane.
fn layers_to_depth(k: u32) -> CellTree {
    let z = 1.0 / f64::from(1u32 << k);
    let faces = [layer(z * 0.75), layer(z * 1.25)].concat();
    unit_cell(&format!("layers, depth {k}"), &faces, &[])
}

/// [`mixed_corner`]'s surface placed in the unit cell's first child so that the floor's largest piece there (0.135) is
/// between the two walls' (0.2025 and 0.09). The planes are stored by area, so the floor is the middle one.
fn mixed_corner_floor_between(flip: bool) -> CellTree {
    let at = p(0.05, 0.3, 0.45);
    let mut quads = mixed_corner(true);
    if flip {
        quads = flipped(&quads);
    }
    let mut faces = Vec::new();
    for (mut c, n) in quads {
        // the walls (the first corner is the origin) are cut along the diagonal that stays out of the child
        if c[0] == DVec3::ZERO {
            c.rotate_left(1);
        }
        let c = c.map(|q| q + at);
        for t in [[c[0], c[1], c[2]], [c[0], c[2], c[3]]] {
            let up = (t[1] - t[0]).cross(t[2] - t[0]).dot(n) > 0.0;
            faces.push(if up {
                Face::new(t[0], t[1], t[2])
            } else {
                Face::new(t[0], t[2], t[1])
            });
        }
    }
    let name = format!("mixed corner, floor between, flipped {flip}");
    unit_cell(&name, &faces, &[])
}

/// A cell no face crosses, wholly past a straight rim: its plane is the face's extension, its side is Outside.
fn past_the_rim() -> CellTree {
    let rim = RimSeg {
        a: p(-1.5, -5.0, 0.5),
        b: p(-1.5, 5.0, 0.5),
        n: DVec3::Z,
        inner: p(-2.0, 0.0, 0.5),
    };
    unit_cell("past the rim", &[], &[rim])
}

/// A sheet of one level holding `cells` at the given (brick, cell) places, ascending.
fn placed(cells: Vec<(u32, usize, CellTree)>) -> AsplSheet {
    let mut level: Vec<AsplBrick> = Vec::new();
    for (brick, cell, tree) in cells {
        if level.last().is_none_or(|b| b.brick != brick) {
            level.push(AsplBrick {
                brick,
                mask: [0; 16],
                cells: Vec::new(),
            });
        }
        let b = level.last_mut().expect("just pushed");
        b.mask[cell / 32] |= 1 << (cell % 32);
        b.cells.push(tree);
    }
    AsplSheet {
        digest: [7; 32],
        levels: vec![Vec::new(), level],
    }
}

/// A leaf of the given combine whose surface planes have the given sides, each with the number of rim planes its
/// combine takes. No geometry: the codes are distinct canonical values, one of them on the octahedral map's edge.
fn leaf(combine: Combine, rim_combine: &[RimSide]) -> CellTree {
    let code = |i: usize| match i {
        0 => [4095, 3000, 7],
        _ => [
            700 + 301 * i as u16,
            2900 - 403 * i as u16,
            65_535 - 259 * i as u16,
        ],
    };
    let mut pairing = Vec::new();
    for (i, side) in rim_combine.iter().enumerate() {
        let k = match side {
            RimSide::Planes(Combine::One) => 1,
            RimSide::Planes(Combine::Max2 | Combine::Min2) => 2,
            RimSide::Planes(_) => 3,
            _ => 0,
        };
        pairing.extend(vec![i as u8; k]);
    }
    let n = rim_combine.len();
    CellTree::Leaf(LeafCodes {
        surface: (0..n).map(code).collect(),
        rims: (n..n + pairing.len()).map(code).collect(),
        combine,
        rim_combine: rim_combine.to_vec(),
        pairing,
    })
}

/// Leaves with 1 to 3 rim planes: every rim combine, and the pairings the sheet scenes do not make.
fn leaves_with_rims() -> Vec<CellTree> {
    use Combine::{Max2, Max3, MaxMin, Min2, Min3, MinMax, One};
    use RimSide::{Inside, Outside, Planes};
    let mut v: Vec<CellTree> = [Max2, Min2, Max3, Min3]
        .into_iter()
        .chain([(0, 1, 2), (1, 0, 2), (2, 0, 1)].map(|(a, b, c)| MaxMin(a, b, c)))
        .chain([(0, 1, 2), (1, 0, 2), (2, 0, 1)].map(|(a, b, c)| MinMax(a, b, c)))
        .map(|c| leaf(One, &[Planes(c)]))
        .collect();
    v.extend([
        leaf(Max2, &[Planes(Max2), Planes(One)]), // pairing 0 0 1
        leaf(Min2, &[Planes(One), Planes(Min2)]), // 0 1 1
        leaf(Max2, &[Inside, Planes(MinMax(2, 0, 1))]), // 1 1 1
        leaf(MaxMin(1, 0, 2), &[Planes(One), Planes(One), Planes(One)]), // 0 1 2
        leaf(Min3, &[Planes(One), Outside, Planes(Max2)]), // 0 2 2
    ]);
    v
}

fn combine_name(c: Combine) -> String {
    match c {
        Combine::One => "0".into(),
        Combine::Max2 => "1".into(),
        Combine::Min2 => "2".into(),
        Combine::Max3 => "3".into(),
        Combine::Min3 => "4".into(),
        Combine::MaxMin(a, b, c) => format!("5:{a}{b}{c}"),
        Combine::MinMax(a, b, c) => format!("6:{a}{b}{c}"),
    }
}

/// What the scenes reached, so that a kind no scene holds is named and not passed over.
#[derive(Default)]
struct Reached {
    kinds: BTreeSet<String>,
    depth: usize,
}

fn tree_lines(t: &CellTree, depth: usize, out: &mut String, seen: &mut Reached) {
    match t {
        CellTree::Leaf(l) => {
            let sides: Vec<String> = l
                .rim_combine
                .iter()
                .map(|r| match r {
                    RimSide::Inside => "I".into(),
                    RimSide::Outside => "O".into(),
                    RimSide::Planes(c) => format!("P{}", combine_name(*c)),
                })
                .collect();
            let combine = combine_name(l.combine);
            let (sides_text, pairs) = (sides.join(","), &l.pairing);
            writeln!(
                out,
                "L {depth} {:?} {:?} {combine} {sides_text} {pairs:?}",
                l.surface, l.rims
            )
            .expect("string");
            seen.depth = seen.depth.max(depth);
            seen.kinds.insert(combine);
            seen.kinds.extend(sides);
        }
        CellTree::Split(children) => {
            let held: Vec<usize> = (0..8).filter(|&k| children[k].is_some()).collect();
            writeln!(out, "S {depth} {held:?}").expect("string");
            for c in children.iter().flatten() {
                tree_lines(c, depth + 1, out, seen);
            }
        }
    }
}

/// The records as the script prints them, from the sheets in memory (no byte of the file is read).
fn lines(sheets: &[AsplSheet], seen: &mut Reached) -> String {
    let mut out = String::new();
    for s in sheets {
        writeln!(out, "SHEET {} {}", s.levels.len(), hex(&s.digest)).expect("string");
        for (li, lv) in s.levels.iter().enumerate() {
            for b in lv {
                let at = (0..512).filter(|c| b.mask[c / 32] >> (c % 32) & 1 == 1);
                for (cell, t) in at.zip(&b.cells) {
                    writeln!(out, "C {li} {} {cell}", b.brick).expect("string");
                    tree_lines(t, 0, &mut out, seen);
                }
            }
        }
    }
    out
}

fn written(sheets: &[AsplSheet]) -> Vec<u8> {
    let mut b = Vec::new();
    write_aspl(&mut b, sheets).expect("write");
    b
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().fold(String::new(), |mut s, b| {
        write!(s, "{b:02x}").expect("string");
        s
    })
}

/// The script's standard output on `bytes`, which it must find under this crate's identifier for the form.
fn second_reader(mode: &str, name: &str, bytes: &[u8]) -> String {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let file =
        PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("second_reader_{name}.aspl"));
    std::fs::write(&file, bytes).expect("write the file");
    let id = hex(&Provenance::sdf().slot_for(StoredForm::PlaneRecords));
    let script = root.join("tests/oracles/aspl_count.py");
    let run = |python: &str| {
        Command::new(python)
            .arg(&script)
            .args([mode, &id])
            .arg(&file)
            .output()
    };
    let out = run("python3")
        .or_else(|_| run("python"))
        .expect("this test needs Python 3 as python3 or python");
    let text = String::from_utf8(out.stdout)
        .expect("utf-8")
        .replace("\r\n", "\n");
    let why = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{name}: {text}{why}");
    text
}

fn sheet_scenes() -> Vec<(String, AsplSheet)> {
    let (s, c) = sin_cos(20f64.to_radians());
    let arc: Vec<(f64, f64)> = (0..=12)
        .map(|k| {
            let (s, c) = sin_cos(f64::from(k) * 0.15);
            (0.4 * s, 0.4 - 0.4 * c)
        })
        .collect();
    let mut quads = vec![
        ("flat".to_string(), strip(&[(0.0, 0.1), (1.0, 0.1)])),
        ("fold".into(), strip(&[(1.0, 0.0), (0.0, 0.0), (c, s)])),
        ("corner".into(), corner()),
        ("arc".into(), strip(&arc)),
    ];
    for floor_last in [false, true] {
        for k in 0..3 {
            let name = format!("mixed corner, floor last {floor_last}, turned {k}");
            quads.push((name, turned(&mixed_corner(floor_last), k)));
        }
    }
    let mut out = Vec::new();
    for (name, q) in quads {
        out.push((name.clone(), sheet_records(&name, &q)));
        let name = format!("{name}, flipped");
        out.push((name.clone(), sheet_records(&name, &flipped(&q))));
    }
    out
}

// Every record the crate wrote is the one the second reader finds: places, split masks, plane codes, combines, rim
// sides and pairings, as one text. The scenes must reach every combine code the format has for surface planes, the
// three rim sides and a leaf at every depth to D_MAX.
#[test]
fn a_reader_written_from_the_format_text_finds_the_same_records() {
    let (names, mut sheets): (Vec<_>, Vec<_>) = sheet_scenes().into_iter().unzip();
    let deep = (3..=D_MAX)
        .map(|k| (4, 30 + k as usize, layers_to_depth(k)))
        .collect();
    let between = [false, true].map(mixed_corner_floor_between);
    sheets.push(placed(
        (7..)
            .zip(0..)
            .zip(between)
            .map(|((b, c), t)| (b, c, t))
            .collect(),
    ));
    sheets.push(placed(vec![(2, 511, past_the_rim())]));
    sheets.push(placed(deep));
    let rims = leaves_with_rims();
    sheets.push(placed(
        (0..).zip(rims).map(|(c, t)| (9, 3 * c, t)).collect(),
    ));
    let mut seen = Reached::default();
    let want = lines(&sheets, &mut seen);
    let bytes = written(&sheets);
    let read = AsplFile::from_bytes(&bytes).expect("the crate reads its own file");
    assert!(read.sheets == sheets, "the crate reads back other sheets");
    let got = second_reader("records", "records", &bytes);
    let first = want.lines().zip(got.lines()).position(|(a, b)| a != b);
    if let Some(i) = first {
        let (w, g) = (want.lines().nth(i), got.lines().nth(i));
        panic!("line {i}: written {w:?}, read {g:?}");
    }
    assert_eq!(want.lines().count(), got.lines().count(), "records");
    println!(
        "second reader: {} sheets ({} scenes), {} records equal, kinds {:?}, depth {}",
        sheets.len(),
        names.len(),
        want.lines().count(),
        seen.kinds,
        seen.depth
    );
    let wanted = [
        "0", "1", "2", "3", "4", "5:012", "5:102", "5:201", "6:012", "6:102", "6:201", "I", "O",
        "P0", "P1", "P2", "P3", "P4", "P5:012", "P5:102", "P5:201", "P6:012", "P6:102", "P6:201",
    ];
    let missing: Vec<_> = wanted
        .iter()
        .filter(|k| !seen.kinds.contains(**k))
        .collect();
    assert!(missing.is_empty(), "no scene reaches {missing:?}");
    assert_eq!(seen.depth, D_MAX as usize, "deepest leaf");
    // the counts of the same file
    let n = |c: char| {
        want.lines()
            .filter(|l| l.starts_with(c) && !l.starts_with("SHEET"))
            .count()
    };
    let count = second_reader("count", "count", &bytes);
    let words: Vec<&str> = count.split_whitespace().collect();
    let field = |name: &str| -> usize {
        let at = words.iter().position(|w| *w == name).expect("field");
        words[at + 1].parse().expect("a number")
    };
    assert_eq!(field("sheets"), sheets.len());
    assert_eq!(field("cells"), n('C'));
    assert_eq!(field("splits"), n('S'));
    assert_eq!(field("leaves"), n('L'));
    assert_eq!(field("file_B"), bytes.len());
    assert_eq!(44 + field("index_B") + field("stream_B"), bytes.len());
}

/// A file of one cell whose leaf is under `n` splits of one child each. The crate's writer does not go past [`D_MAX`], so
/// the splits are put in as bytes.
fn leaf_under_splits(n: u32) -> Vec<u8> {
    const LEAF: usize = 8; // header, one plane (5), combine, rim combine
    let mut b = written(&[placed(vec![(2, 0, past_the_rim())])]);
    let at = b.len() - LEAF;
    let size = b[at - 4..at].try_into().expect("4 bytes");
    assert_eq!(
        u32::from_le_bytes(size),
        LEAF as u32,
        "the stream is the leaf"
    );
    b.splice(at..at, [0x80, 0x01].repeat(n as usize));
    b[at - 4..at].copy_from_slice(&(LEAF as u32 + 2 * n).to_le_bytes());
    b
}

/// Compares the two readers' verdicts on the damaged copies of `b` (how many the crate reads and refuses).
fn same_verdicts(name: &str, b: &[u8]) -> (usize, usize) {
    let verdict = |x: &[u8]| {
        if AsplFile::from_bytes(x).is_ok() {
            '1'
        } else {
            '0'
        }
    };
    let mut x = b.to_vec();
    let mut want = String::with_capacity(9 * b.len());
    for i in 0..b.len() {
        for k in 0..8 {
            x[i] ^= 1 << k;
            want.push(verdict(&x));
            x[i] ^= 1 << k;
        }
    }
    want.extend((0..b.len()).map(|n| verdict(&b[..n])));
    let got = second_reader("verdicts", name, b);
    let got = got.trim_end();
    assert_eq!(want.len(), got.len(), "{name}: damaged copies");
    let differ: Vec<usize> = want
        .bytes()
        .zip(got.bytes())
        .enumerate()
        .filter(|(_, (a, b))| a != b)
        .map(|(i, _)| i)
        .collect();
    let at = differ.first().map(|i| (i / 8, i % 8));
    assert!(
        differ.is_empty(),
        "{name}: {} verdicts differ, the first at byte, bit {at:?} (past the last byte: truncations)",
        differ.len()
    );
    (want.matches('1').count(), want.matches('0').count())
}

// The two readers take and refuse the same damaged copies of a file: every single-bit flip and every truncation.
#[test]
fn both_readers_refuse_the_same_damaged_files() {
    let sheets = [
        sheet_records("corner", &corner()),
        placed(vec![(2, 0, past_the_rim()), (2, 40, layers_to_depth(1))]),
        placed(
            (0..)
                .zip(leaves_with_rims())
                .map(|(c, t)| (0, c, t))
                .collect(),
        ),
    ];
    let (read, refused) = same_verdicts("verdicts", &written(&sheets));
    println!("second reader: {read} damaged copies read, {refused} refused");
    assert!(read > 0 && refused > 0, "one verdict only");
}

/// Both readers take (`read`) or refuse `b` itself, and agree on its damaged copies. One byte more makes the file itself
/// the last truncation.
fn same_verdict_on_file(name: &str, mut b: Vec<u8>, read: bool) {
    assert_eq!(AsplFile::from_bytes(&b).is_ok(), read, "{name}");
    b.push(0);
    same_verdicts(name, &b);
}

// A split below D_MAX is refused by both. No single-bit flip of a written file makes one, so the files are built.
#[test]
fn both_readers_refuse_a_split_below_the_deepest_level() {
    for (splits, read) in [(D_MAX, true), (D_MAX + 1, false)] {
        same_verdict_on_file(&format!("splits_{splits}"), leaf_under_splits(splits), read);
    }
}

// Pairing bytes out of order are refused by both. A single-bit flip also changes how many rim planes a surface plane
// has, which another check refuses, so the files are built: the same bytes in another order.
#[test]
fn both_readers_refuse_pairing_bytes_out_of_order() {
    let sides = [
        RimSide::Planes(Combine::Max2),
        RimSide::Planes(Combine::One),
    ];
    let b = written(&[placed(vec![(2, 0, leaf(Combine::Max2, &sides))])]);
    let at = b.len() - 3;
    assert_eq!(b[at..], [0, 0, 1], "the file ends with the pairing bytes");
    for (pairing, read) in [([0, 0, 1], true), ([0, 1, 0], false), ([1, 0, 0], false)] {
        let mut b = b.clone();
        b[at..].copy_from_slice(&pairing);
        same_verdict_on_file(
            &format!("pairing_{pairing:?}").replace([' ', '[', ']', ','], ""),
            b,
            read,
        );
    }
}
