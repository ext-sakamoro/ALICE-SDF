//! WGSL emit for [`Sdf2dNode`]: the 2D tree as the `sdf_eval` of a [`WgslShader`]
//!
//! # MODEL
//!
//! - Equation: the WGSL computes, per point, the same expressions as [`eval_2d`], in the same
//!   operand order. What depends only on the tree (a rotation's sine and cosine, a polygon's edge
//!   distance, a Bezier's sample points, a segment's direction) is computed here on the CPU with
//!   the same calls as [`eval_2d`], so it carries the CPU's bits; what depends on the point runs on
//!   the GPU with WGSL built-ins (`sqrt`, `atan2`, `sin`, `cos`, `%`, `min`, `max`).
//! - Units: the tree's own (the shader reads `p.xy` of the point and ignores `p.z`).
//! - Constants are written as `bitcast<f32>(0x…u)`, the exact bits, never as decimal text.
//! - Font grids ([`Sdf2dNode::FontGlyph`]) are read from the shader's node data (binding 4,
//!   `alice_node_data`), 4096 values per glyph, in tree order.
//! - Approximation: the GPU built-ins are not correctly rounded and `%` on `f32` is
//!   `x - y * trunc(x / y)` in WGSL, so the GPU distance is compared with [`eval_2d`] within a
//!   relative tolerance of 1e-5 against `max(|d|, 1)`, set from two adapters (lavapipe worst
//!   3.7e-6, a discrete NVIDIA GPU on Vulkan worst 6.6e-7; the CPU value is the reference); `min` / `max` of a NaN
//!   is not defined in WGSL, so NaN inputs are outside the contract. `atan2(0, 0)` is not defined
//!   in WGSL either: at the origin the emit writes the CPU's value (a star's or polygon's centre).
//! - Verified by `tests/sdf2d_wgsl_oracle.rs` (every variant validates through naga; on a GPU
//!   every variant's distances agree with [`eval_2d`] within the measured tolerance).

use super::transpiler::{TranspileMode, WgslShader};
use crate::compiled::real::LawMinMax;
#[cfg(doc)]
use crate::sdf2d::eval_2d;
use crate::sdf2d::Sdf2dNode;

/// The values of one font grid ([`Sdf2dNode::FontGlyph`])
const GLYPH_GRID: usize = 4096;

/// The cubic Bezier sample count of the CPU evaluator (`eval_bezier_distance`)
const BEZIER_SAMPLES: u32 = 16;

/// The exact bits of `v` as a WGSL expression
fn lit(v: f32) -> String {
    format!("bitcast<f32>({:#010x}u)", v.to_bits())
}

/// The emitter state: the statements so far, the next variable number, the node data
struct Emit2d {
    body: String,
    next: u32,
    data: Vec<f32>,
}

impl Emit2d {
    /// Bind `expr` to a fresh name and return the name
    fn bind(&mut self, expr: &str) -> String {
        let name = format!("v{}", self.next);
        self.next += 1;
        self.body.push_str("    let ");
        self.body.push_str(&name);
        self.body.push_str(" = ");
        self.body.push_str(expr);
        self.body.push_str(";\n");
        name
    }

    /// The length of `(x, y)` on the GPU, `sqrt(x * x + y * y)` (names or expressions)
    fn wgsl_length(&mut self, x: &str, y: &str) -> String {
        self.bind(&format!("sqrt({x} * {x} + {y} * {y})"))
    }

    /// `atan2(py, px)` on the GPU; at the origin, where WGSL leaves the value open, the value
    /// `alice_det_math::atan2` gives there (the CPU's)
    fn angle(&mut self, py: &str, px: &str) -> String {
        let origin = lit(alice_det_math::atan2(0.0, 0.0));
        self.bind(&format!(
            "select(atan2({py}, {px}), {origin}, {px} == 0.0 && {py} == 0.0)"
        ))
    }

    /// The point relative to `center`: `(px, py)`
    fn rel(&mut self, p: &str, center: [f32; 2]) -> (String, String) {
        let px = self.bind(&format!("{p}.x - {}", lit(center[0])));
        let py = self.bind(&format!("{p}.y - {}", lit(center[1])));
        (px, py)
    }

    /// The distance of `node` at the `vec2<f32>` named `p`
    #[allow(clippy::too_many_lines)] // one arm per variant, each the WGSL of the matching eval_2d arm
    fn node(&mut self, node: &Sdf2dNode, p: &str) -> String {
        match node {
            Sdf2dNode::Circle { center, radius } => {
                let (dx, dy) = self.rel(p, *center);
                let h = self.wgsl_length(&dx, &dy);
                self.bind(&format!("{h} - {}", lit(*radius)))
            }
            Sdf2dNode::Rect {
                center,
                half_extents,
            } => self.rect(p, *center, *half_extents, None),
            Sdf2dNode::RoundedRect {
                center,
                half_extents,
                corner_radius,
            } => self.rect(p, *center, *half_extents, Some(*corner_radius)),
            Sdf2dNode::Line { a, b, thickness } => {
                let (pax, pay) = self.rel(p, *a);
                let ba = [b[0] - a[0], b[1] - a[1]];
                let ba_sq = ba[0] * ba[0] + (ba[1] * ba[1]);
                let t = if ba_sq > 1e-10 {
                    self.bind(&format!(
                        "clamp(({pax} * {bx} + {pay} * {by}) / {sq}, 0.0, 1.0)",
                        bx = lit(ba[0]),
                        by = lit(ba[1]),
                        sq = lit(ba_sq)
                    ))
                } else {
                    lit(0.0)
                };
                let dx = self.bind(&format!("{} * -{t} + {pax}", lit(ba[0])));
                let dy = self.bind(&format!("{} * -{t} + {pay}", lit(ba[1])));
                let h = self.wgsl_length(&dx, &dy);
                self.bind(&format!("{h} - {}", lit(*thickness)))
            }
            Sdf2dNode::UnevenCapsule { a, b, ra, rb } => {
                let (ex, ey) = (b[0] - a[0], b[1] - a[1]);
                let h = alice_det_math::hypot(ex, ey);
                let (px, py) = self.rel(p, *a);
                if h <= (ra - rb).abs() {
                    let ha = self.wgsl_length(&px, &py);
                    let da = self.bind(&format!("{ha} - {}", lit(*ra)));
                    let (qx, qy) = self.rel(p, *b);
                    let hb = self.wgsl_length(&qx, &qy);
                    let db = self.bind(&format!("{hb} - {}", lit(*rb)));
                    return self.bind(&format!("min({da}, {db})"));
                }
                let (ux, uy) = (ex / h, ey / h);
                let along = self.bind(&format!("{px} * {} + {py} * {}", lit(ux), lit(uy)));
                let across = self.bind(&format!("abs({py} * {} - {px} * {})", lit(ux), lit(uy)));
                // sdf_uneven_capsule_2d_core(across, along, ra, rb, h)
                let bb = (ra - rb) / h;
                let aa = (1.0 - bb * bb).law_max(0.0).sqrt();
                let k = self.bind(&format!("{} * {across} + {} * {along}", lit(-bb), lit(aa)));
                let near = self.wgsl_length(&across, &along);
                let near = self.bind(&format!("{near} - {}", lit(*ra)));
                let up = self.bind(&format!("{along} - {}", lit(h)));
                let far = self.wgsl_length(&across, &up);
                let far = self.bind(&format!("{far} - {}", lit(*rb)));
                let side = self.bind(&format!(
                    "{across} * {} + {along} * {} - {}",
                    lit(aa),
                    lit(bb),
                    lit(*ra)
                ));
                self.bind(&format!(
                    "select(select({side}, {far}, {k} > {akh}), {near}, {k} < 0.0)",
                    akh = lit(aa * h)
                ))
            }
            Sdf2dNode::Bezier {
                p0,
                p1,
                p2,
                p3,
                thickness,
            } => {
                let mut best = String::new();
                for i in 0..=BEZIER_SAMPLES {
                    let [bx, by] = bezier_sample(i, *p0, *p1, *p2, *p3);
                    let dx = self.bind(&format!("{p}.x - {}", lit(bx)));
                    let dy = self.bind(&format!("{p}.y - {}", lit(by)));
                    let d2 = self.bind(&format!("{dx} * {dx} + {dy} * {dy}"));
                    best = if best.is_empty() {
                        d2
                    } else {
                        self.bind(&format!("min({best}, {d2})"))
                    };
                }
                self.bind(&format!("sqrt({best}) - {}", lit(*thickness)))
            }
            Sdf2dNode::FontGlyph {
                data,
                bbox_min,
                bbox_max,
                ..
            } => self.glyph(p, data, *bbox_min, *bbox_max),
            Sdf2dNode::FilledOutline { contours } => self.filled(p, contours),
            Sdf2dNode::Ring {
                center,
                outer_radius,
                thickness,
            } => {
                let (dx, dy) = self.rel(p, *center);
                let h = self.wgsl_length(&dx, &dy);
                self.bind(&format!(
                    "abs({h} - {}) - {}",
                    lit(*outer_radius),
                    lit(*thickness)
                ))
            }
            Sdf2dNode::RegularPolygon {
                center,
                radius,
                sides,
            } => {
                #[allow(clippy::cast_precision_loss)] // a side count far below 2^24
                let n = (*sides).max(3) as f32;
                let sector = std::f32::consts::TAU / n;
                let half = sector * 0.5;
                let edge = radius * alice_det_math::cos(half);
                let side = radius * alice_det_math::sin(half);
                let (px, py) = self.rel(p, *center);
                let angle = self.angle(&py, &px);
                let s = lit(sector);
                let a = self.bind(&format!("({angle} % {s} + {s}) % {s} - {}", lit(half)));
                let r = self.wgsl_length(&px, &py);
                let dx = self.bind(&format!("{r} * cos({a}) + -{}", lit(edge)));
                let dy = self.bind(&format!("abs({r} * sin({a})) - {}", lit(side)));
                let corner = self.wgsl_length(&dx, &dy);
                self.bind(&format!("select({dx}, {corner}, {dx} > 0.0 && {dy} > 0.0)"))
            }
            Sdf2dNode::Star {
                center,
                outer_radius,
                inner_radius,
                points,
            } => {
                #[allow(clippy::cast_precision_loss)] // a point count far below 2^24
                let n = (*points).max(3) as f32;
                let sector = std::f32::consts::PI / n;
                let two = 2.0 * sector;
                let (px, py) = self.rel(p, *center);
                let r = self.wgsl_length(&px, &py);
                let angle = self.angle(&py, &px);
                let w = lit(two);
                let a = self.bind(&format!("({w} + {angle} % {w}) % {w}"));
                let s = lit(sector);
                let t = self.bind(&format!("min({a} / {s}, 2.0 - {a} / {s})"));
                self.bind(&format!(
                    "{r} - ({} + {} * {t})",
                    lit(*inner_radius),
                    lit(outer_radius - inner_radius)
                ))
            }
            Sdf2dNode::Ellipse { center, semi_axes } => {
                let (a, b) = (semi_axes[0], semi_axes[1]);
                if a < 1e-10 || b < 1e-10 {
                    return lit(f32::MAX);
                }
                let (dx, dy) = self.rel(p, *center);
                let nx = self.bind(&format!("abs({dx}) / {}", lit(a)));
                let ny = self.bind(&format!("abs({dy}) / {}", lit(b)));
                let r = self.wgsl_length(&nx, &ny);
                self.bind(&format!(
                    "select(({r} - 1.0) * {} / max({r}, 1.0), {}, {r} < 1e-10)",
                    lit(a.law_max(b)),
                    lit(-a.law_min(b))
                ))
            }
            Sdf2dNode::Onion { child, thickness } => {
                let d = self.node(child, p);
                self.bind(&format!("abs({d}) - {}", lit(*thickness)))
            }
            Sdf2dNode::Union(a, b) => {
                let (da, db) = (self.node(a, p), self.node(b, p));
                self.bind(&format!("min({da}, {db})"))
            }
            Sdf2dNode::Subtract(a, b) => {
                let (da, db) = (self.node(a, p), self.node(b, p));
                self.bind(&format!("max({da}, -{db})"))
            }
            Sdf2dNode::Intersect(a, b) => {
                let (da, db) = (self.node(a, p), self.node(b, p));
                self.bind(&format!("max({da}, {db})"))
            }
            Sdf2dNode::SmoothUnion { a, b, k } => {
                let (da, db) = (self.node(a, p), self.node(b, p));
                if *k < 1e-10 {
                    return self.bind(&format!("min({da}, {db})"));
                }
                let kk = lit(*k);
                let h = self.bind(&format!(
                    "clamp(({kk} - abs({da} - {db})) / {kk}, 0.0, 1.0)"
                ));
                self.bind(&format!("({h} * {h} * {kk}) * -0.25 + min({da}, {db})"))
            }
            Sdf2dNode::Translate { child, offset } => {
                let q = self.bind(&format!(
                    "vec2<f32>({p}.x - {}, {p}.y - {})",
                    lit(offset[0]),
                    lit(offset[1])
                ));
                self.node(child, &q)
            }
            Sdf2dNode::Rotate { child, angle } => {
                let (s, c) = alice_det_math::sin_cos(*angle);
                let (s, c) = (lit(s), lit(c));
                let q = self.bind(&format!(
                    "vec2<f32>({p}.x * {c} + {p}.y * {s}, -{p}.x * {s} + {p}.y * {c})"
                ));
                self.node(child, &q)
            }
            Sdf2dNode::Scale { child, factor } => {
                let inv = lit(1.0 / factor);
                let q = self.bind(&format!("vec2<f32>({p}.x * {inv}, {p}.y * {inv})"));
                let d = self.node(child, &q);
                self.bind(&format!("{d} * {}", lit(*factor)))
            }
        }
    }

    /// [`Sdf2dNode::Rect`] (`corner` `None`) and [`Sdf2dNode::RoundedRect`]
    fn rect(&mut self, p: &str, center: [f32; 2], half: [f32; 2], corner: Option<f32>) -> String {
        let (px, py) = self.rel(p, center);
        let round = corner.map_or_else(String::new, |r| format!(" + {}", lit(r)));
        let dx = self.bind(&format!("abs({px}) - {}{round}", lit(half[0])));
        let dy = self.bind(&format!("abs({py}) - {}{round}", lit(half[1])));
        let ox = self.bind(&format!("max({dx}, 0.0)"));
        let oy = self.bind(&format!("max({dy}, 0.0)"));
        let outside = self.bind(&format!("sqrt({ox} * {ox} + {oy} * {oy})"));
        let inside = self.bind(&format!("min(max({dx}, {dy}), 0.0)"));
        match corner {
            Some(r) => self.bind(&format!("{outside} + {inside} - {}", lit(r))),
            None => self.bind(&format!("{outside} + {inside}")),
        }
    }

    /// A fresh variable name (for a `var` or a loop index)
    fn fresh(&mut self) -> String {
        let name = format!("v{}", self.next);
        self.next += 1;
        name
    }

    /// [`Sdf2dNode::FilledOutline`]: the points go to the node data (`x`, `y` per point, contour
    /// after contour) and one loop per contour walks its edges in the CPU's order (the closing edge
    /// from the last point first), keeping the winding number and the nearest edge
    fn filled(&mut self, p: &str, contours: &[Vec<[f32; 2]>]) -> String {
        let winding = self.fresh();
        let nearest = self.fresh();
        self.body
            .push_str(&format!("    var {winding}: i32 = 0;\n"));
        self.body
            .push_str(&format!("    var {nearest}: f32 = {};\n", lit(1e10)));
        let tiny = lit(1e-12);
        for contour in contours.iter().filter(|c| c.len() >= 3) {
            let offset = self.data.len();
            let n = contour.len();
            self.data.reserve(2 * n);
            for point in contour {
                self.data.extend_from_slice(point);
            }
            let [i, j, pr, cu, ex, ey, rx, ry, turn, len2, t, dx, dy] =
                std::array::from_fn(|_| self.fresh());
            self.body.push_str(&format!(
                "    for (var {i}: u32 = 0u; {i} < {n}u; {i} = {i} + 1u) {{
        let {j} = select({i} - 1u, {last}u, {i} == 0u);
        let {pr} = vec2<f32>(alice_node_data[{offset}u + 2u * {j}], alice_node_data[{offset}u + 2u * {j} + 1u]);
        let {cu} = vec2<f32>(alice_node_data[{offset}u + 2u * {i}], alice_node_data[{offset}u + 2u * {i} + 1u]);
        let {ex} = {cu}.x - {pr}.x;
        let {ey} = {cu}.y - {pr}.y;
        let {rx} = {p}.x - {pr}.x;
        let {ry} = {p}.y - {pr}.y;
        let {turn} = {ex} * {ry} - {ey} * {rx};
        if ({pr}.y <= {p}.y) {{
            if ({cu}.y > {p}.y && {turn} > 0.0) {{ {winding} = {winding} + 1; }}
        }} else if ({cu}.y <= {p}.y && {turn} < 0.0) {{ {winding} = {winding} - 1; }}
        let {len2} = {ex} * {ex} + {ey} * {ey};
        let {t} = clamp(({rx} * {ex} + {ry} * {ey}) / {len2}, 0.0, 1.0);
        let {dx} = {rx} - {ex} * {t};
        let {dy} = {ry} - {ey} * {t};
        {nearest} = min({nearest}, select(sqrt({dx} * {dx} + {dy} * {dy}), sqrt({rx} * {rx} + {ry} * {ry}), {len2} < {tiny}));
    }}
",
                last = n - 1,
            ));
        }
        self.bind(&format!("select({nearest}, -{nearest}, {winding} != 0)"))
    }

    /// [`Sdf2dNode::FontGlyph`]: the grid goes to the node data, read bilinearly
    fn glyph(&mut self, p: &str, data: &[f32; 4096], lo: [f32; 2], hi: [f32; 2]) -> String {
        let (w, h) = (hi[0] - lo[0], hi[1] - lo[1]);
        if w < 1e-10 || h < 1e-10 {
            return lit(f32::MAX);
        }
        let offset = self.data.len();
        self.data.reserve(GLYPH_GRID);
        self.data.extend_from_slice(data);
        let (wl, hl) = (lit(w), lit(h));
        let u = self.bind(&format!("({p}.x - {}) / {wl}", lit(lo[0])));
        let v = self.bind(&format!("({p}.y - {}) / {hl}", lit(lo[1])));
        let inside = self.bind(&format!(
            "{u} >= 0.0 && {u} <= 1.0 && {v} >= 0.0 && {v} <= 1.0"
        ));
        let dx = self.bind(&format!(
            "select(select(0.0, ({u} - 1.0) * {wl}, {u} > 1.0), -{u} * {wl}, {u} < 0.0)"
        ));
        let dy = self.bind(&format!(
            "select(select(0.0, ({v} - 1.0) * {hl}, {v} > 1.0), -{v} * {hl}, {v} < 0.0)"
        ));
        let outside = self.wgsl_length(&dx, &dy);
        // inside the box u, v are in [0, 1]; the clamp only keeps the reads in range outside it
        let fx = self.bind(&format!("clamp({u}, 0.0, 1.0) * 63.0"));
        let fy = self.bind(&format!("clamp({v}, 0.0, 1.0) * 63.0"));
        let ix = self.bind(&format!("min(u32({fx}), 62u)"));
        let iy = self.bind(&format!("min(u32({fy}), 62u)"));
        let tx = self.bind(&format!("{fx} - f32({ix})"));
        let ty = self.bind(&format!("{fy} - f32({iy})"));
        let i00 = self.bind(&format!("{offset}u + {iy} * 64u + {ix}"));
        let d00 = self.bind(&format!("alice_node_data[{i00}]"));
        let d10 = self.bind(&format!("alice_node_data[{i00} + 1u]"));
        let d01 = self.bind(&format!("alice_node_data[{i00} + 64u]"));
        let d11 = self.bind(&format!("alice_node_data[{i00} + 65u]"));
        let top = self.bind(&format!("({d10} - {d00}) * {tx} + {d00}"));
        let bottom = self.bind(&format!("({d11} - {d01}) * {tx} + {d01}"));
        let grid = self.bind(&format!("({bottom} - {top}) * {ty} + {top}"));
        self.bind(&format!("select({outside}, {grid}, {inside})"))
    }
}

/// Sample `i` of `BEZIER_SAMPLES` on the cubic, computed as `eval_bezier_distance` computes it
fn bezier_sample(i: u32, p0: [f32; 2], p1: [f32; 2], p2: [f32; 2], p3: [f32; 2]) -> [f32; 2] {
    #[allow(clippy::cast_precision_loss)] // i <= 16
    let t = i as f32 / BEZIER_SAMPLES as f32;
    let it = 1.0 - t;
    let it2 = it * it;
    let t2 = t * t;
    let bx = (t2 * t) * p3[0]
        + ((3.0 * it * t2) * p2[0] + ((it2 * it) * p0[0] + (3.0 * it2 * t * p1[0])));
    let by = (t2 * t) * p3[1]
        + ((3.0 * it * t2) * p2[1] + ((it2 * it) * p0[1] + (3.0 * it2 * t * p1[1])));
    [bx, by]
}

impl WgslShader {
    /// The WGSL of a 2D tree: `sdf_eval(p)` returns the tree's distance at `p.xy` (`p.z` is not
    /// read), constants baked in ([`TranspileMode::Hardcoded`]); font grids go to the node data,
    /// so [`super::GpuEvaluator::from_shader`] binds them
    #[must_use]
    pub fn transpile_2d(node: &Sdf2dNode) -> Self {
        let mut e = Emit2d {
            body: String::new(),
            next: 0,
            data: Vec::new(),
        };
        let d = e.node(node, "p2");
        let source = format!(
            "fn sdf_eval(p: vec3<f32>) -> f32 {{\n    let p2 = p.xy;\n{}    return {d};\n}}\n",
            e.body
        );
        Self {
            source,
            helper_count: 0,
            param_layout: Vec::new(),
            mode: TranspileMode::Hardcoded,
            workgroup_size: 256,
            node_data: e.data,
        }
    }
}
