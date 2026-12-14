//! field_set_check <dir or file>...
//!
//! The file check of a sheet field set that marches on plane records only: every regular file named (a directory is
//! read one level deep) is classed by its first four bytes, not by its name, so a renamed sidecar is still seen.
//! The set passes when it holds at least one ASHF field, at least one ASPL record sidecar and no ASKC triangle sidecar.
//! It fails (exit 1, one line naming the cause) on an ASKC file, on a set with no field or no record sidecar, and on a
//! set where no file was read at all (an empty or mistyped path compares nothing and must not pass).

use std::path::PathBuf;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        return Err("usage: field_set_check <dir or file>...".into());
    }
    let mut files: Vec<PathBuf> = Vec::new();
    for a in &args {
        let p = PathBuf::from(a);
        if p.is_dir() {
            let mut entries: Vec<PathBuf> = std::fs::read_dir(&p)?
                .map(|e| e.map(|e| e.path()))
                .collect::<Result<_, _>>()?;
            entries.sort();
            files.extend(entries.into_iter().filter(|e| e.is_file()));
        } else {
            files.push(p);
        }
    }
    let (mut ashf, mut aspl, mut askc, mut other) = (0usize, 0usize, Vec::new(), 0usize);
    for f in &files {
        let bytes = std::fs::read(f)?;
        match bytes.get(..4) {
            Some(b"ASHF") => ashf += 1,
            Some(b"ASPL") => aspl += 1,
            Some(b"ASKC") => askc.push(f.display().to_string()),
            _ => other += 1,
        }
    }
    println!(
        "[field_set_check] {} files read: {ashf} ASHF, {aspl} ASPL, {} ASKC, {other} other",
        files.len(),
        askc.len()
    );
    if files.is_empty() {
        return Err("no file read: the set compares nothing".into());
    }
    if !askc.is_empty() {
        return Err(format!("the set holds ASKC triangle sidecars: {}", askc.join(", ")).into());
    }
    if ashf == 0 || aspl == 0 {
        return Err(format!(
            "the set needs an ASHF field and an ASPL record sidecar ({ashf} ASHF, {aspl} ASPL)"
        )
        .into());
    }
    Ok(())
}
