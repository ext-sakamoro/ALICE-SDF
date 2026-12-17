//! The smooth section stack's law as shader source (GLSL, HLSL, WGSL; MSL through the WGSL emit).
//!
//! Written in the loft template's WGSL-like notation and rendered per dialect by the same rewrite
//! (`loft_shader::render_template`), so every language carries the statements of
//! [`crate::primitives::SmoothSectionStack::eval`] in the same order: the level search, the Hermite
//! weights, per level the even-odd signed distance to its loops (the loft's closed-curve closest point,
//! `loft_shader::closed_curve_shader`, over this stack's control points and uniform
//! knots), the bound's knots, the continuous clamp and the end extrusion.
//!
//! The data is one module-scope float array (`flatten`): a head `[n, lmax, r0, eps]`, the levels,
//! the knots, per level the offset of its descriptor, then per level `[count, (m, offset) × count]`
//! and the control points `(x, z)` of every loop, then the far hull's `n − 3` boxes `[cx, hx, cy, hy, cz, hz]`.

use crate::compiled::loft_shader::{closed_curve_shader, render_template};
use crate::compiled::transpiler_common::lit;
use crate::primitives::SmoothSectionStack;

/// The flat block of a stack (see the module doc)
#[must_use]
pub(crate) fn flatten(st: &SmoothSectionStack) -> Vec<f32> {
    let n = st.levels.len();
    let (lmax, r0, eps) = st.shader_params();
    let mut out = vec![n as f32, lmax, r0, eps];
    out.extend_from_slice(&st.levels);
    out.extend_from_slice(st.knots());
    let desc_at = out.len();
    out.extend(std::iter::repeat_n(0.0, n));
    let mut descs = Vec::with_capacity(n);
    for lv in &st.loops {
        descs.push(out.len());
        out.push(lv.len() as f32);
        let slots = out.len();
        out.extend(std::iter::repeat_n(0.0, 2 * lv.len()));
        for (k, lp) in lv.iter().enumerate() {
            out[slots + 2 * k] = lp.len() as f32;
            out[slots + 2 * k + 1] = out.len() as f32;
            for p in lp {
                out.push(p.x);
                out.push(p.y);
            }
        }
    }
    for (i, d) in descs.into_iter().enumerate() {
        out[desc_at + i] = d as f32;
    }
    // the far hull: one box per interpolated interval, `[cx, hx, cy, hy, cz, hz]`, at the end of the block
    for b in st.hull() {
        out.extend_from_slice(b);
    }
    out
}

fn template(name: &str, arr: &str, flat: &[f32]) -> String {
    let n = flat[0] as usize;
    let (lv, kn, ds) = (4, 4 + n, 4 + 2 * n);
    let lfar = lit(flat[1] * (1.0 + 2.0 * flat[3]));
    let r0 = lit(flat[2]);
    let e2 = lit(1.0 + 2.0 * flat[3]);
    let (y1, yl) = (lit(flat[lv + 1]), lit(flat[lv + n - 2]));
    // the loops' constant trip counts: the most loops on a level and the most control points in a
    // loop (the data's counts stop the loops earlier; bad data cannot run them past these)
    let (mut lmax, mut mmax) = (1usize, 1usize);
    // the reads' index ranges from this stack's own data (fixed at emit): the descriptors `d`, their
    // loop slots `d + 1 + 2k` / `d + 2 + 2k` (`k` < count), the points `o + 2j` (`j` < m)
    let (mut dlo, mut dhi, mut slo, mut shi, mut plo, mut phi) =
        (usize::MAX, 0usize, usize::MAX, 0usize, usize::MAX, 0usize);
    for l in 0..n {
        let d = flat[ds + l] as usize;
        let cnt = flat[d] as usize;
        lmax = lmax.max(cnt);
        dlo = dlo.min(d);
        dhi = dhi.max(d);
        for k in 0..cnt {
            let (m, o) = (flat[d + 1 + 2 * k] as usize, flat[d + 2 + 2 * k] as usize);
            mmax = mmax.max(m);
            slo = slo.min(d + 1);
            shi = shi.max(d + 2 + 2 * k);
            plo = plo.min(o);
            phi = phi.max(o + 2 * m.max(1) - 1);
        }
    }
    let (slo1, shi1, plo1) = (slo + 1, shi - 1, plo + 1);
    let phi0 = phi - 1;
    let (dsn, lv2, lvn3, lvn4, lv1, lvn2, lv3, lvn1) = (
        ds + n - 1,
        lv + 2,
        lv + n - 3,
        lv + n - 4,
        lv + 1,
        lv + n - 2,
        lv + 3,
        lv + n - 1,
    );
    let (kn1, knn3, kn2, knn2) = (kn + 1, kn + n - 3, kn + 2, kn + n - 2);
    let curve = closed_curve_shader(
        name,
        "o: I, m: I",
        "o, m",
        "m",
        mmax,
        &format!("{name}_pt"),
        &format!("{name}_sk"),
    );
    let nm3 = n - 3;
    // the far hull's boxes: the last 6 (n − 3) floats; the reads `hb + 6k + c` (k < n − 3)
    let hb = flat.len() - 6 * nm3;
    let hlast = hb + 6 * (nm3 - 1);
    let hr = |c: usize| format!("{} + 6 * k + {c} @ {}..{}", hb, hb + c, hlast + c);
    let (h0, h1, h2, h3, h4, h5) = (hr(0), hr(1), hr(2), hr(3), hr(4), hr(5));
    // the search for the span: `i == k` at the read of iteration `k`, so the read ranges over
    // lv + 2 ..= lv + nm3, both from the loop's own bounds. At the smallest stack (4 levels) the loop
    // has no iteration, its range is empty, and neither is emitted: `i` stays 1
    let search = if nm3 > 1 {
        let (lo, hi) = (lv + 2, lv + nm3);
        format!(
            "    for (var k: I = 1; k < {nm3}; k++) {{\n        if (yc > {arr}[{lv} + i + 1 @ {lo}..{hi}]) {{ i = i + 1; }} else {{ break; }}\n    }}\n"
        )
    } else {
        String::new()
    };
    // the wrap is integer: a float divide here can become a multiply by the rounded reciprocal, whose
    // floor is one short at an exact multiple (41 · (1 / 41) < 1 in f32), a point past the loop. The
    // curve code asks for j ≥ −2 and m ≥ 3, so j + 4m ≥ 0 and `%` means the same in every dialect
    format!(
        "fn {name}_pt(o: I, m: I, j: I) -> V2 {{
    var k: I = (j + 4 * m) % m;
    return V2({arr}[o + 2 * k @ {plo}..{phi0}], {arr}[o + 2 * k + 1 @ {plo1}..{phi}]);
}}
fn {name}_sk(i: I) -> F {{
    return F(i);
}}
{curve}fn {name}_lvl(l: I, q: V2) -> F {{
    var dsc: I = I({arr}[{ds} + l @ {ds}..{dsn}]);
    var cnt: I = I({arr}[dsc @ {dlo}..{dhi}]);
    var best: F = 3.0e38;
    var sg: F = 1.0;
    for (var k: I = 0; k < {lmax}; k++) {{
        if (k >= cnt) {{ break; }}
        var m: I = I({arr}[dsc + 1 + 2 * k @ {slo}..{shi1}]);
        var o: I = I({arr}[dsc + 2 + 2 * k @ {slo1}..{shi}]);
        var d: F = {name}_ccd(o, m, q);
        if (d < 0.0) {{ sg = -sg; }}
        best = min(best, abs(d));
    }}
    return sg * best;
}}
fn {name}(p: V3) -> F {{
    var q: V2 = V2(p.x, p.z);
    var yc: F = min(max(p.y, {y1}), {yl});
    var i: I = 1;
{search}    var ya: F = {arr}[{lv} + i - 1 @ {lv}..{lvn4}];
    var yb: F = {arr}[{lv} + i @ {lv1}..{lvn3}];
    var yd: F = {arr}[{lv} + i + 1 @ {lv2}..{lvn2}];
    var ye: F = {arr}[{lv} + i + 2 @ {lv3}..{lvn1}];
    var t: F = min(max((yc - yb) / (yd - yb), 0.0), 1.0);
    var dl: F = yd - yb;
    var a1: F = dl / (yd - ya);
    var a2: F = dl / (ye - yb);
    var t2: F = t * t;
    var t3: F = t * t * t;
    var h00: F = 2.0 * t3 - 3.0 * t2 + 1.0;
    var h10: F = t3 - 2.0 * t2 + t;
    var h01: F = -2.0 * t3 + 3.0 * t2;
    var h11: F = t3 - t2;
    var f: F = 0.0;
    f = f + (-h10 * a1) * {name}_lvl(i - 1, q);
    f = f + (h00 - h11 * a2) * {name}_lvl(i, q);
    f = f + (h01 + h10 * a1) * {name}_lvl(i + 1, q);
    f = f + (h11 * a2) * {name}_lvl(i + 2, q);
    var l: F = ((1.0 - t) * {arr}[{kn} + i @ {kn1}..{knn3}] + t * {arr}[{kn} + i + 1 @ {kn2}..{knn2}]) * {e2};
    var d2: F = f / l;
    if (abs(f) > {r0} * l) {{ d2 = sign(f) * ({r0} + (abs(f) - {r0} * l) / {lfar}); }}
    var dw: F = max({y1} - p.y, p.y - {yl});
    var ow: V2 = V2(max(d2, 0.0), max(dw, 0.0));
    var hd: F = 3.0e38;
    for (var k: I = 0; k < {nm3}; k++) {{
        var qx: F = abs(p.x - {arr}[{h0}]) - {arr}[{h1}];
        var qy: F = abs(p.y - {arr}[{h2}]) - {arr}[{h3}];
        var qz: F = abs(p.z - {arr}[{h4}]) - {arr}[{h5}];
        var bd: F = length(V3(max(qx, 0.0), max(qy, 0.0), max(qz, 0.0))) + min(max(max(qx, qy), qz), 0.0);
        hd = min(hd, bd);
    }}
    return max(min(max(d2, dw), 0.0) + length(ow), hd - {r0});
}}
"
    )
}

/// The stack's module-scope functions in `dialect` over the array `arr`; the field is `{name}(p)`
#[must_use]
pub(crate) fn stack_functions(name: &str, arr: &str, flat: &[f32], dialect: &str) -> String {
    render_template(&template(name, arr, flat), dialect)
}
