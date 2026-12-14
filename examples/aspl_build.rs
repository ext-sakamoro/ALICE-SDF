//! aspl_build <field.ashf> <geom.asgm> <out.aspl>: the plane records of every sheet of a field (design: the s
//! cells, at the records' own cover bound `position_bound(h)` per level, and the d_b cells around the rim, `kink_build::record_cells`, each built in its box from the level index by
//! `plane_file::sheet_cells`), written as an ASPL sidecar under this crate's semantics identifier. The file is then
//! read back onto the field's level index (`AsplSheet::cell_boxes`) and every record compared with what was built
//! (`plane_file::same_records`: planes bit for bit, and `s`, `d_b` and the acceptance at 125 points per leaf); any
//! difference fails the run. The geometry file is the one askc_build reads (ASGM v1 / v2).

use std::io::{BufReader, Read};

use alice_sdf::sheet_field::kink_build::SheetGeom;
use alice_sdf::sheet_field::plane_cell::Built;
use alice_sdf::sheet_field::plane_file::{
    same_records, sheet_cells, write_aspl, AsplFile, AsplSheet, CellTree,
};
use alice_sdf::sheet_field::stream::AshfIndex;
use glam::DVec3;

fn u32_at(b: &[u8], o: &mut usize) -> u32 {
    let v = u32::from_le_bytes(b[*o..*o + 4].try_into().expect("4 bytes"));
    *o += 4;
    v
}

fn f64_at(b: &[u8], o: &mut usize) -> f64 {
    let v = f64::from_le_bytes(b[*o..*o + 8].try_into().expect("8 bytes"));
    *o += 8;
    v
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    // the cover is derived from each level's cell size (record_cells); a fifth argument (the old constant eps) is
    // refused rather than ignored
    if a.len() != 4 {
        return Err("usage: aspl_build <field.ashf> <geom.asgm> <out.aspl> (the record cover is position_bound(h) per level; no eps argument)".into());
    }
    if std::path::Path::new(&a[3]).exists() {
        return Err(format!("{} exists (never overwritten)", a[3]).into());
    }
    let mut fh = BufReader::new(std::fs::File::open(&a[1])?);
    let ix = AshfIndex::scan(&mut fh)?;
    let mut g = Vec::new();
    std::fs::File::open(&a[2])?.read_to_end(&mut g)?;
    if g.get(..4) != Some(b"ASGM".as_slice()) {
        return Err("not an ASGM file".into());
    }
    let mut o = 4;
    let gver = u32_at(&g, &mut o);
    if !(1..=2).contains(&gver) {
        return Err(format!("ASGM version {gver}").into());
    }
    let ns = u32_at(&g, &mut o) as usize;
    let sheets = ix.read_sheets(&mut fh, 0..ns)?;
    if sheets.len() != ns {
        return Err(format!("{} sheets in the field, {ns} in the geometry", sheets.len()).into());
    }
    let mut out = Vec::with_capacity(ns);
    // per sheet, the built cells that hold surface (the ones the file stores), in file order
    let mut kept: Vec<Vec<(DVec3, DVec3, Built)>> = Vec::with_capacity(ns);
    let (mut cells, mut near) = (0usize, [0usize; 4]);
    for sh in &sheets {
        let slab = f64_at(&g, &mut o);
        let nv = u32_at(&g, &mut o) as usize;
        let verts: Vec<DVec3> = (0..nv)
            .map(|_| DVec3::new(f64_at(&g, &mut o), f64_at(&g, &mut o), f64_at(&g, &mut o)))
            .collect();
        let nf = u32_at(&g, &mut o) as usize;
        let faces: Vec<[u32; 3]> = (0..nf)
            .map(|_| [u32_at(&g, &mut o), u32_at(&g, &mut o), u32_at(&g, &mut o)])
            .collect();
        let nr = u32_at(&g, &mut o) as usize;
        let rim: Vec<[u32; 2]> = (0..nr)
            .map(|_| [u32_at(&g, &mut o), u32_at(&g, &mut o)])
            .collect();
        let attr = if gver >= 2 { u32_at(&g, &mut o) } else { 0 };
        // the records take no attribute (UV and author normals stay with the trilinear field), so they are skipped
        if attr & 1 == 1 {
            o += nf * 6 * 8;
        }
        if attr & 2 == 2 {
            o += nf * 9 * 8;
        }
        let geom = SheetGeom {
            verts: &verts,
            faces: &faces,
            rim: &rim,
            slab,
            uv: None,
            nrm: None,
        };
        let (built, n) = sheet_cells(&geom, sh)?;
        cells += built.len();
        for (t, v) in near.iter_mut().zip(n) {
            *t += v;
        }
        out.push(AsplSheet::from_cells(sh, &built)?);
        kept.push(
            built
                .into_iter()
                .filter(|c| matches!(CellTree::from_built(&c.built, c.lo, c.hi), Ok(Some(_))))
                .map(|c| (c.lo, c.hi, c.built))
                .collect(),
        );
    }
    if o != g.len() {
        return Err(format!("geometry: {} trailing bytes", g.len() - o).into());
    }
    let tmp = format!("{}.tmp", a[3]);
    let n = write_aspl(
        &mut std::io::BufWriter::new(std::fs::File::create(&tmp)?),
        &out,
    )?;
    std::fs::rename(&tmp, &a[3])?;
    // read the file back onto the field's level index and compare every record with what was built
    let file = AsplFile::from_bytes(&std::fs::read(&a[3])?)
        .map_err(|e| format!("read back: {}", e.message()))?;
    let (mut leaves_cells, mut points) = (0usize, 0usize);
    for (si, (sh, built)) in sheets.iter().zip(&kept).enumerate() {
        let read = file.sheets[si].cell_boxes(sh)?;
        if read.len() != built.len() {
            return Err(format!(
                "sheet {si}: {} cells read back, {} built",
                read.len(),
                built.len()
            )
            .into());
        }
        for ((lo, hi, tree), (blo, bhi, b)) in read.iter().zip(built) {
            if lo.to_array().map(f64::to_bits) != blo.to_array().map(f64::to_bits)
                || hi.to_array().map(f64::to_bits) != bhi.to_array().map(f64::to_bits)
            {
                return Err(format!("sheet {si}: cell box {lo:?} read back, {blo:?} built").into());
            }
            points += same_records(b, &tree.to_built(*lo, *hi), *lo, *hi)?;
            leaves_cells += 1;
        }
    }
    if leaves_cells == 0 && cells != 0 {
        return Err("no record cell compared".into());
    }
    println!(
        "[aspl_build] {ns} sheets: record cells {cells}, stored {leaves_cells}, near orderings seen {} empty {} resolved {} refused {}, {} bytes, cover position_bound(h) per level",
        near[0], near[1], near[2], near[3], n
    );
    println!("[aspl_build] read back: {leaves_cells} cells and {points} points bit-equal");
    Ok(())
}
