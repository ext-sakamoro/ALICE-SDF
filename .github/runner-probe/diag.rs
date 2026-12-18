
/// diagnostic (not committed): where "all" takes its largest gap, which part wins there, and that part's own gap
#[test]
fn diag_contraction_argmax() {
    let Some(cxx) = cxx() else { panic!("no c++") };
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("diag_cgap");
    std::fs::create_dir_all(&dir).expect("scratch");
    let pts = points(20_000);
    let t = trees();
    let mut per: Vec<(&str, Vec<f32>, Vec<f32>)> = Vec::new();
    for (name, node) in &t {
        let off = values(&cxx, &dir, name, node, &pts, "off");
        let fast = values(&cxx, &dir, name, node, &pts, "fast");
        let mut g: Vec<(f32, usize)> = pts.iter().enumerate().map(|(i, p)| ((off[i] - fast[i]).abs() / eval(node, *p).abs().max(1.0), i)).collect();
        g.sort_by(|a, b| b.0.total_cmp(&a.0));
        println!("DIAG scene {name} top5 {:?}", g.iter().take(5).map(|(v, i)| (*v, *i, pts[*i].to_array())).collect::<Vec<_>>());
        per.push((name, off, fast));
    }
    let all = &t[3].1;
    let (_, aoff, afast) = &per[3];
    let mut g: Vec<(f32, usize)> = pts.iter().enumerate().map(|(i, p)| ((aoff[i] - afast[i]).abs() / eval(all, *p).abs().max(1.0), i)).collect();
    g.sort_by(|a, b| b.0.total_cmp(&a.0));
    let parts: [(&str, &SdfNode, Vec3); 3] = [("big_smooth_stack", &t[0].1, Vec3::ZERO), ("section_stack", &t[1].1, Vec3::new(0.8, 0.0, 0.0)), ("lofts", &t[2].1, Vec3::new(0.0, 0.0, 0.8))];
    for (v, i) in g.iter().take(5) {
        let p = pts[*i];
        println!("DIAG all gap {v:e} at #{i} {:?} cpu {} off {} fast {}", p.to_array(), eval(all, p), aoff[*i], afast[*i]);
        for (pn, node, o) in &parts {
            let q = p - *o;
            let qo = values(&cxx, &dir, &format!("{pn}_q"), node, &[q], "off")[0];
            let qf = values(&cxx, &dir, &format!("{pn}_q"), node, &[q], "fast")[0];
            let c = eval(node, q);
            println!("DIAG   part {pn} cpu {c} off {qo} fast {qf} own gap {:e} (vs all off {} fast {})", (qo - qf).abs() / c.abs().max(1.0), aoff[*i], afast[*i]);
        }
    }
}
