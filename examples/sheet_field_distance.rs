//! `Sheet::distance`: a threshold test that does not read a lower bound as a distance.
//!
//! A plane sheet whose bricks with x > 0 are inactive. At the same height above the plane, a point over the active
//! half is `Exact` (within 0.5 of the sheet), a point over the inactive half is `AtLeast` (`Sheet::sample` reports the
//! same kind of number there, but it is only the outside lower bound, so `within` refuses it at any threshold).
//! `Sheet::answering_cell` names the cell the reader uses for the first one and none for the second.

use alice_sdf::sheet_field::build::{level_from_fn, sheet};
use alice_sdf::sheet_field::{Distance, ValidRule};
use glam::Vec3;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let lo = Vec3::new(-8.0 + 0.013, -8.0 + 0.021, -1.0 + 0.007);
    let lv = level_from_fn(lo, 0.25, [8, 8, 1], |c, _e| c.x < 0.0, |p| vec![p.z, -1.0])?;
    let sh = sheet(vec![lv])?;
    for p in [Vec3::new(-4.0, 1.0, 0.3), Vec3::new(4.0, 1.0, 0.3)] {
        let d = sh.distance(p, ValidRule::CellV1);
        let kind = match d {
            Distance::Exact(_) => "exact",
            Distance::AtLeast(_) => "at least",
        };
        println!(
            "p {p}: {kind} {:.4}, within 0.5: {}, sample().f {:.4}, answering cell {:?}",
            d.f(),
            d.within(0.5),
            sh.sample(p, ValidRule::CellV1).f,
            sh.answering_cell(p)
        );
    }
    Ok(())
}
