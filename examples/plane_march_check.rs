//! plane_march_check <field.ashf> <records.aspl> [rays per axis, default 64]: marches a field on its plane records.
//!
//! The records are attached to the field's sheets (`plane_march::attach_planes`: a record file built on another level index is
//! refused; so is one with another number of sheets than the field), then one grid of rays per axis is marched through the box of all sheets. Printed: the
//! record cells, the rays with their hits and the hits that read a record, and the cost report of the record march
//! (`plane_march::take_record_march_cost`). Fails when the sheets hold no record cell, when no ray hits a record, or
//! when a hit's side of a record / interpolated cell face was decided by rounding.

use std::io::BufReader;

use alice_sdf::sheet_field::plane_file::AsplFile;
use alice_sdf::sheet_field::plane_march::{attach_planes, take_record_march_cost, EvalSource};
use alice_sdf::sheet_field::stream::AshfIndex;
use alice_sdf::sheet_field::{MarchResult, SheetField, ValidRule};
use glam::Vec3;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    if !(3..=4).contains(&a.len()) {
        return Err("usage: plane_march_check <field.ashf> <records.aspl> [rays per axis]".into());
    }
    let n: u16 = a.get(3).map_or(Ok(64), |s| s.parse())?;
    let mut fh = BufReader::new(std::fs::File::open(&a[1])?);
    let ix = AshfIndex::scan(&mut fh)?;
    let file = AsplFile::from_bytes(&std::fs::read(&a[2])?)?;
    let ns = file.sheets.len();
    if ns != ix.spans.len() {
        return Err(format!(
            "{ns} sheets in the record file, {} in the field",
            ix.spans.len()
        )
        .into());
    }
    let mut sheets = ix.read_sheets(&mut fh, 0..ns)?;
    attach_planes(&file, &mut sheets, 0)?;
    let held = sheets.iter().filter_map(|s| s.planes.as_ref());
    let cells: usize = held.clone().map(|p| p.len()).sum();
    let without = held.filter(|p| p.is_empty()).count();
    println!("[plane_march_check] {ns} sheets, {without} without a record, {cells} record cells");
    if cells == 0 {
        return Err("no record cell attached".into());
    }
    let (lo, hi) = sheets
        .iter()
        .fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(lo, hi), s| {
            (
                Vec3::select(s.lo.cmplt(lo), s.lo, lo),
                Vec3::select(s.hi.cmpgt(hi), s.hi, hi),
            )
        });
    let field = SheetField::new(sheets, ValidRule::CellV1);
    let (mut rays, mut hits, mut on_records) = (0usize, 0usize, 0usize);
    let _ = take_record_march_cost();
    for dir in [Vec3::X, Vec3::Y, Vec3::Z] {
        let (u, v) = (
            Vec3::new(dir.y, dir.z, dir.x),
            Vec3::new(dir.z, dir.x, dir.y),
        );
        let size = hi - lo;
        let len = size.dot(dir) + 2.0;
        for i in 0..n {
            for j in 0..n {
                let at = |k: u16| (f32::from(k) + 0.5) / f32::from(n);
                let o = lo + u * (size.dot(u) * at(i)) + v * (size.dot(v) * at(j)) - dir;
                rays += 1;
                if let MarchResult::Hit(h) = field.march_decided(o, dir, len)? {
                    hits += 1;
                    let at_hit = field.sheets[h.sheet].sample(o + dir * h.t, field.rule);
                    on_records += usize::from(at_hit.source == EvalSource::Record);
                }
            }
        }
    }
    let cost = take_record_march_cost();
    println!("[plane_march_check] {rays} rays, {hits} hits, {on_records} on records; {cost:?}");
    if on_records == 0 {
        return Err("no ray hit a record: nothing was checked".into());
    }
    if cost.fallback_face_accepts != 0 {
        return Err(format!(
            "{} hits decided by rounding at a face between a record cell and an interpolated one",
            cost.fallback_face_accepts
        )
        .into());
    }
    Ok(())
}
