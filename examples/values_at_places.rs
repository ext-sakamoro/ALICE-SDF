//! The values of a stored tree at places read from standard input.
//!
//! One place per line, `x y z`; one value per line comes back, in the same order, with every digit of
//! the f32. The number of places goes to standard error; none is a failure.
//!
//! # Running
//! ```bash
//! cargo run --release --example values_at_places -- tree.json < places.txt > values.txt
//! ```
//!
//! Author: Moroya Sakamoto

use std::io::{BufRead, BufWriter, Write};

use alice_sdf::eval::eval;
use alice_sdf::io::from_json_string_unverified;
use glam::Vec3;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args()
        .nth(1)
        .ok_or("usage: values_at_places <tree.json> < places")?;
    // a tree written by hand carries no identifier of the arithmetic: read, and said to be so
    let (tree, semantics) =
        from_json_string_unverified(&std::fs::read_to_string(&path)?)?.into_parts();
    let mut out = BufWriter::new(std::io::stdout().lock());
    let mut places = 0_usize;
    for line in std::io::stdin().lock().lines() {
        let line = line?;
        let numbers = line
            .split_whitespace()
            .map(str::parse::<f32>)
            .collect::<Result<Vec<_>, _>>()?;
        let &[x, y, z] = numbers.as_slice() else {
            return Err(format!("a place is three numbers: {line:?}").into());
        };
        writeln!(out, "{:.9e}", eval(&tree.root, Vec3::new(x, y, z)))?;
        places += 1;
    }
    out.flush()?;
    eprintln!(
        "{places} places, {} nodes, semantics {semantics:?}",
        tree.node_count()
    );
    if places == 0 {
        return Err("no place was read".into());
    }
    Ok(())
}
