//! sheet_query <field.ashf> [--askc <kink.askc>] accepts <qx> <qy> <qz> <nx> <ny> <nz> <eps>
//! sheet_query <field.ashf> [--askc <kink.askc>] march <ox> <oy> <oz> <dx> <dy> <dz> <tmax> [steps]
//!
//! One query on a sheet field read from its files. `accepts`: `SheetField::accepts_within`, whether the march accepts
//! a crossing on the segment `q - eps n .. q + eps n` (n unit). `march`: `SheetField::march_decision`, the march along
//! the ray with the rule that decided it, the last sample's `t` and the first live sheet's `g` there. Both print one
//! line; an error of the query (a window no step budget decides, a bad argument) is printed and fails the run.

use std::io::BufReader;

use alice_sdf::sheet_field::kink::KinkFile;
use alice_sdf::sheet_field::stream::AshfIndex;
use alice_sdf::sheet_field::{MarchResult, SheetField};
use glam::Vec3;

fn nums(a: &[String], n: usize) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    if a.len() < n {
        return Err(format!("{n} numbers wanted, {} given", a.len()).into());
    }
    Ok(a[..n]
        .iter()
        .map(|s| s.parse::<f32>())
        .collect::<Result<_, _>>()?)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    let usage = "usage: sheet_query <field.ashf> [--askc <kink.askc>] (accepts qx qy qz nx ny nz eps | march ox oy oz dx dy dz tmax [steps])";
    if a.len() < 3 {
        return Err(usage.into());
    }
    let mut fh = BufReader::new(std::fs::File::open(&a[1])?);
    let ix = AshfIndex::scan(&mut fh)?;
    let mut sheets = ix.read_sheets(&mut fh, 0..ix.spans.len())?;
    let mut i = 2;
    if a[i] == "--askc" {
        let path = a.get(i + 1).ok_or(usage)?;
        let kink = KinkFile::read(&mut BufReader::new(std::fs::File::open(path)?))?;
        kink.attach(&mut sheets, 0)?;
        i += 2;
    }
    let field = SheetField::new(sheets, ix.rule);
    let rest = a.get(i + 1..).unwrap_or(&[]);
    match a.get(i).map(String::as_str) {
        Some("accepts") => {
            let v = nums(rest, 7)?;
            let (q, n) = (Vec3::new(v[0], v[1], v[2]), Vec3::new(v[3], v[4], v[5]));
            let got = field.accepts_within(q, n, v[6])?;
            println!(
                "[sheet_query] accepts_within q {q} n {n} eps {}: {got}",
                v[6]
            );
        }
        Some("march") => {
            let v = nums(rest, 7)?;
            let steps: u32 = rest.get(7).map_or(Ok(4096), |s| s.parse())?;
            let (o, d) = (Vec3::new(v[0], v[1], v[2]), Vec3::new(v[3], v[4], v[5]));
            let (res, dec) = field.march_decision(o, d, v[6], steps, false);
            let what = match res {
                MarchResult::Hit(h) => format!("hit t {} sheet {}", h.t, h.sheet),
                MarchResult::Miss => "miss".to_string(),
                MarchResult::Undecided => "undecided".to_string(),
            };
            println!(
                "[sheet_query] march {what}: decided by {:?}, t_prev {}, t_last {}, floor step {}, g_last {}",
                dec.by, dec.t_prev, dec.t_last, dec.floor_step, dec.g_last
            );
        }
        _ => return Err(usage.into()),
    }
    Ok(())
}
