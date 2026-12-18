//! PySdfNode struct definition and primitive constructors.

use glam::{Vec2, Vec3};
use pyo3::prelude::*;

use crate::types::SdfNode;

/// Python-visible SdfNode wrapper
// pyo3 0.29+: `#[pyclass]` on Clone types で自動導出される `FromPyObject` は
// 将来 opt-in 化予定 (`from_py_object` 属性で明示、deprecation warning を出さないため)
// 既存の Python callsite が引き続き SdfNode を関数引数で受けられるよう明示 opt-in
#[pyclass(name = "SdfNode", from_py_object)]
#[derive(Clone)]
pub struct PySdfNode {
    pub(crate) inner: SdfNode,
}

#[pymethods]
impl PySdfNode {
    /// Create a sphere
    #[staticmethod]
    const fn sphere(radius: f32) -> Self {
        Self {
            inner: SdfNode::sphere(radius),
        }
    }

    /// Create a box
    #[staticmethod]
    fn box3d(width: f32, height: f32, depth: f32) -> Self {
        Self {
            inner: SdfNode::box3d(width, height, depth),
        }
    }

    /// Create a cylinder
    #[staticmethod]
    fn cylinder(radius: f32, height: f32) -> Self {
        Self {
            inner: SdfNode::cylinder(radius, height),
        }
    }

    /// Create a torus
    #[staticmethod]
    const fn torus(major_radius: f32, minor_radius: f32) -> Self {
        Self {
            inner: SdfNode::torus(major_radius, minor_radius),
        }
    }

    /// Create a capsule
    #[staticmethod]
    const fn capsule(ax: f32, ay: f32, az: f32, bx: f32, by: f32, bz: f32, radius: f32) -> Self {
        Self {
            inner: SdfNode::capsule(Vec3::new(ax, ay, az), Vec3::new(bx, by, bz), radius),
        }
    }

    /// Create a plane
    #[staticmethod]
    fn plane(nx: f32, ny: f32, nz: f32, distance: f32) -> Self {
        Self {
            inner: SdfNode::Plane {
                normal: Vec3::new(nx, ny, nz).normalize(),
                distance,
            },
        }
    }

    /// Create a cone
    #[staticmethod]
    fn cone(radius: f32, height: f32) -> Self {
        Self {
            inner: SdfNode::cone(radius, height),
        }
    }

    /// Create an ellipsoid
    #[staticmethod]
    const fn ellipsoid(rx: f32, ry: f32, rz: f32) -> Self {
        Self {
            inner: SdfNode::ellipsoid(rx, ry, rz),
        }
    }

    /// Create a rounded cone
    #[staticmethod]
    fn rounded_cone(r1: f32, r2: f32, height: f32) -> Self {
        Self {
            inner: SdfNode::rounded_cone(r1, r2, height),
        }
    }

    /// Create a pyramid
    #[staticmethod]
    fn pyramid(height: f32) -> Self {
        Self {
            inner: SdfNode::pyramid(height),
        }
    }

    /// Create an octahedron
    #[staticmethod]
    const fn octahedron(size: f32) -> Self {
        Self {
            inner: SdfNode::octahedron(size),
        }
    }

    /// Create a hexagonal prism along Z: `hex_radius` is the distance from the axis to the flat sides
    /// (the apothem; the corners sit at `2·hex_radius/√3`), `height` the full height
    #[staticmethod]
    fn hex_prism(hex_radius: f32, height: f32) -> Self {
        Self {
            inner: SdfNode::hex_prism(hex_radius, height),
        }
    }

    /// Create a chain link
    #[staticmethod]
    fn link(length: f32, r1: f32, r2: f32) -> Self {
        Self {
            inner: SdfNode::link(length, r1, r2),
        }
    }

    /// Create a triangle from 3 vertices (9 floats)
    #[staticmethod]
    const fn triangle(
        ax: f32,
        ay: f32,
        az: f32,
        bx: f32,
        by: f32,
        bz: f32,
        cx: f32,
        cy: f32,
        cz: f32,
    ) -> Self {
        Self {
            inner: SdfNode::triangle(
                Vec3::new(ax, ay, az),
                Vec3::new(bx, by, bz),
                Vec3::new(cx, cy, cz),
            ),
        }
    }

    /// Create a quadratic Bezier curve tube (9 floats + radius)
    #[staticmethod]
    const fn bezier(
        ax: f32,
        ay: f32,
        az: f32,
        bx: f32,
        by: f32,
        bz: f32,
        cx: f32,
        cy: f32,
        cz: f32,
        radius: f32,
    ) -> Self {
        Self {
            inner: SdfNode::bezier(
                Vec3::new(ax, ay, az),
                Vec3::new(bx, by, bz),
                Vec3::new(cx, cy, cz),
                radius,
            ),
        }
    }

    /// Create a quadratic Bezier tube whose radius varies along the curve
    /// (9 floats + radius at the start, the middle of the curve parameter, the end)
    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    const fn tapered_bezier(
        ax: f32,
        ay: f32,
        az: f32,
        bx: f32,
        by: f32,
        bz: f32,
        cx: f32,
        cy: f32,
        cz: f32,
        ra: f32,
        rb: f32,
        rc: f32,
    ) -> Self {
        Self {
            inner: SdfNode::tapered_bezier(
                Vec3::new(ax, ay, az),
                Vec3::new(bx, by, bz),
                Vec3::new(cx, cy, cz),
                ra,
                rb,
                rc,
            ),
        }
    }

    /// Create a rounded box
    #[staticmethod]
    const fn rounded_box(hx: f32, hy: f32, hz: f32, round_radius: f32) -> Self {
        Self {
            inner: SdfNode::rounded_box(hx, hy, hz, round_radius),
        }
    }

    /// Create a capped cone
    #[staticmethod]
    fn capped_cone(height: f32, r1: f32, r2: f32) -> Self {
        Self {
            inner: SdfNode::capped_cone(height, r1, r2),
        }
    }

    /// Create a capped torus
    #[staticmethod]
    const fn capped_torus(major_radius: f32, minor_radius: f32, cap_angle: f32) -> Self {
        Self {
            inner: SdfNode::capped_torus(major_radius, minor_radius, cap_angle),
        }
    }

    /// Create a rounded cylinder
    #[staticmethod]
    fn rounded_cylinder(radius: f32, round_radius: f32, height: f32) -> Self {
        Self {
            inner: SdfNode::rounded_cylinder(radius, round_radius, height),
        }
    }

    /// Create a triangular prism
    #[staticmethod]
    fn triangular_prism(width: f32, depth: f32) -> Self {
        Self {
            inner: SdfNode::triangular_prism(width, depth),
        }
    }

    /// Create a cut sphere
    #[staticmethod]
    const fn cut_sphere(radius: f32, cut_height: f32) -> Self {
        Self {
            inner: SdfNode::cut_sphere(radius, cut_height),
        }
    }

    /// Create a cut hollow sphere
    #[staticmethod]
    const fn cut_hollow_sphere(radius: f32, cut_height: f32, thickness: f32) -> Self {
        Self {
            inner: SdfNode::cut_hollow_sphere(radius, cut_height, thickness),
        }
    }

    /// Create a death star shape
    #[staticmethod]
    const fn death_star(ra: f32, rb: f32, d: f32) -> Self {
        Self {
            inner: SdfNode::death_star(ra, rb, d),
        }
    }

    /// Create a solid angle
    #[staticmethod]
    const fn solid_angle(angle: f32, radius: f32) -> Self {
        Self {
            inner: SdfNode::solid_angle(angle, radius),
        }
    }

    /// Create a rhombus
    #[staticmethod]
    fn rhombus(la: f32, lb: f32, height: f32, round_radius: f32) -> Self {
        Self {
            inner: SdfNode::rhombus(la, lb, height, round_radius),
        }
    }

    /// Create a horseshoe shape
    #[staticmethod]
    fn horseshoe(angle: f32, radius: f32, length: f32, width: f32, thickness: f32) -> Self {
        Self {
            inner: SdfNode::horseshoe(angle, radius, length, width, thickness),
        }
    }

    /// Create a vesica shape
    #[staticmethod]
    fn vesica(radius: f32, dist: f32) -> Self {
        Self {
            inner: SdfNode::vesica(radius, dist),
        }
    }

    /// Create an infinite cylinder
    #[staticmethod]
    const fn infinite_cylinder(radius: f32) -> Self {
        Self {
            inner: SdfNode::infinite_cylinder(radius),
        }
    }

    /// Create an infinite cone
    #[staticmethod]
    const fn infinite_cone(angle: f32) -> Self {
        Self {
            inner: SdfNode::infinite_cone(angle),
        }
    }

    /// Create a gyroid surface
    #[staticmethod]
    const fn gyroid(scale: f32, thickness: f32) -> Self {
        Self {
            inner: SdfNode::gyroid(scale, thickness),
        }
    }

    /// Create a 3D heart
    #[staticmethod]
    const fn heart(size: f32) -> Self {
        Self {
            inner: SdfNode::heart(size),
        }
    }

    /// Create a tube (hollow cylinder)
    #[staticmethod]
    fn tube(outer_radius: f32, thickness: f32, height: f32) -> Self {
        Self {
            inner: SdfNode::tube(outer_radius, thickness, height),
        }
    }

    /// Create a barrel
    #[staticmethod]
    fn barrel(radius: f32, height: f32, bulge: f32) -> Self {
        Self {
            inner: SdfNode::barrel(radius, height, bulge),
        }
    }

    /// Create a diamond shape
    #[staticmethod]
    fn diamond_shape(radius: f32, height: f32) -> Self {
        Self {
            inner: SdfNode::diamond(radius, height),
        }
    }

    /// Create a chamfered cube
    #[staticmethod]
    fn chamfered_cube(width: f32, height: f32, depth: f32, chamfer: f32) -> Self {
        Self {
            inner: SdfNode::chamfered_cube(width, height, depth, chamfer),
        }
    }

    /// Create a Schwarz P surface (TPMS)
    #[staticmethod]
    const fn schwarz_p(scale: f32, thickness: f32) -> Self {
        Self {
            inner: SdfNode::schwarz_p(scale, thickness),
        }
    }

    /// Create a superellipsoid
    #[staticmethod]
    fn superellipsoid(width: f32, height: f32, depth: f32, e1: f32, e2: f32) -> Self {
        Self {
            inner: SdfNode::superellipsoid(width, height, depth, e1, e2),
        }
    }

    /// Create a rounded X shape
    #[staticmethod]
    fn rounded_x(width: f32, round_radius: f32, height: f32) -> Self {
        Self {
            inner: SdfNode::rounded_x(width, round_radius, height),
        }
    }

    /// Create a pie (sector) shape
    #[staticmethod]
    fn pie(angle: f32, radius: f32, height: f32) -> Self {
        Self {
            inner: SdfNode::pie(angle, radius, height),
        }
    }

    /// Create a trapezoid
    #[staticmethod]
    fn trapezoid(r1: f32, r2: f32, trap_height: f32, depth: f32) -> Self {
        Self {
            inner: SdfNode::trapezoid(r1, r2, trap_height, depth),
        }
    }

    /// Create a parallelogram
    #[staticmethod]
    fn parallelogram(width: f32, para_height: f32, skew: f32, depth: f32) -> Self {
        Self {
            inner: SdfNode::parallelogram(width, para_height, skew, depth),
        }
    }

    /// Create a tunnel
    #[staticmethod]
    fn tunnel(width: f32, height_2d: f32, depth: f32) -> Self {
        Self {
            inner: SdfNode::tunnel(width, height_2d, depth),
        }
    }

    /// Create an uneven capsule
    #[staticmethod]
    fn uneven_capsule(r1: f32, r2: f32, cap_height: f32, depth: f32) -> Self {
        Self {
            inner: SdfNode::uneven_capsule(r1, r2, cap_height, depth),
        }
    }

    /// Create an egg shape
    #[staticmethod]
    const fn egg(ra: f32, rb: f32) -> Self {
        Self {
            inner: SdfNode::egg(ra, rb),
        }
    }

    /// Create an arc shape (thick ring sector)
    #[staticmethod]
    fn arc_shape(aperture: f32, radius: f32, thickness: f32, height: f32) -> Self {
        Self {
            inner: SdfNode::arc_shape(aperture, radius, thickness, height),
        }
    }

    /// Create a moon (crescent) shape
    #[staticmethod]
    fn moon(d: f32, ra: f32, rb: f32, height: f32) -> Self {
        Self {
            inner: SdfNode::moon(d, ra, rb, height),
        }
    }

    /// Create a cross (plus) shape
    #[staticmethod]
    fn cross_shape(length: f32, thickness: f32, round_radius: f32, height: f32) -> Self {
        Self {
            inner: SdfNode::cross_shape(length, thickness, round_radius, height),
        }
    }

    /// Create a blobby cross (organic) shape
    #[staticmethod]
    fn blobby_cross(size: f32, height: f32) -> Self {
        Self {
            inner: SdfNode::blobby_cross(size, height),
        }
    }

    /// Create a parabola segment
    #[staticmethod]
    fn parabola_segment(width: f32, para_height: f32, depth: f32) -> Self {
        Self {
            inner: SdfNode::parabola_segment(width, para_height, depth),
        }
    }

    /// Create a regular N-sided polygon prism
    #[staticmethod]
    fn regular_polygon(radius: f32, n_sides: u32, height: f32) -> Self {
        Self {
            inner: SdfNode::regular_polygon(radius, n_sides, height),
        }
    }

    /// Create a star polygon prism
    #[staticmethod]
    fn star_polygon(radius: f32, n_points: u32, m: f32, height: f32) -> Self {
        Self {
            inner: SdfNode::star_polygon(radius, n_points, m, height),
        }
    }

    /// Create a staircase shape (at most `MAX_STAIR_STEPS` = 4096 steps; more raises `ValueError`)
    #[staticmethod]
    fn stairs_shape(step_width: f32, step_height: f32, n_steps: u32, depth: f32) -> PyResult<Self> {
        SdfNode::try_stairs(step_width, step_height, n_steps, depth)
            .map(|inner| Self { inner })
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))
    }

    /// Create a helix (spiral tube)
    #[staticmethod]
    fn helix(major_r: f32, minor_r: f32, pitch: f32, height: f32) -> Self {
        Self {
            inner: SdfNode::helix(major_r, minor_r, pitch, height),
        }
    }

    /// Create a regular tetrahedron
    #[staticmethod]
    const fn tetrahedron(size: f32) -> Self {
        Self {
            inner: SdfNode::tetrahedron(size),
        }
    }

    /// Create a regular dodecahedron
    #[staticmethod]
    const fn dodecahedron(radius: f32) -> Self {
        Self {
            inner: SdfNode::dodecahedron(radius),
        }
    }

    /// Create a regular icosahedron
    #[staticmethod]
    const fn icosahedron(radius: f32) -> Self {
        Self {
            inner: SdfNode::icosahedron(radius),
        }
    }

    /// Create a truncated octahedron
    #[staticmethod]
    const fn truncated_octahedron(radius: f32) -> Self {
        Self {
            inner: SdfNode::truncated_octahedron(radius),
        }
    }

    /// Create a truncated icosahedron (soccer ball)
    #[staticmethod]
    const fn truncated_icosahedron(radius: f32) -> Self {
        Self {
            inner: SdfNode::truncated_icosahedron(radius),
        }
    }

    /// Create a box frame (wireframe box)
    #[staticmethod]
    const fn box_frame(hx: f32, hy: f32, hz: f32, edge: f32) -> Self {
        Self {
            inner: SdfNode::box_frame(Vec3::new(hx, hy, hz), edge),
        }
    }

    /// Create a diamond surface (TPMS)
    #[staticmethod]
    const fn diamond_surface(scale: f32, thickness: f32) -> Self {
        Self {
            inner: SdfNode::diamond_surface(scale, thickness),
        }
    }

    /// Create a neovius surface (TPMS)
    #[staticmethod]
    const fn neovius(scale: f32, thickness: f32) -> Self {
        Self {
            inner: SdfNode::neovius(scale, thickness),
        }
    }

    /// Create a lidinoid surface (TPMS)
    #[staticmethod]
    const fn lidinoid(scale: f32, thickness: f32) -> Self {
        Self {
            inner: SdfNode::lidinoid(scale, thickness),
        }
    }

    /// Create an IWP surface (TPMS)
    #[staticmethod]
    const fn iwp(scale: f32, thickness: f32) -> Self {
        Self {
            inner: SdfNode::iwp(scale, thickness),
        }
    }

    /// Create an FRD surface (TPMS)
    #[staticmethod]
    const fn frd(scale: f32, thickness: f32) -> Self {
        Self {
            inner: SdfNode::frd(scale, thickness),
        }
    }

    /// Create a Fischer-Koch S surface (TPMS)
    #[staticmethod]
    const fn fischer_koch_s(scale: f32, thickness: f32) -> Self {
        Self {
            inner: SdfNode::fischer_koch_s(scale, thickness),
        }
    }

    /// Create a PMY surface (TPMS)
    #[staticmethod]
    const fn pmy(scale: f32, thickness: f32) -> Self {
        Self {
            inner: SdfNode::pmy(scale, thickness),
        }
    }

    /// Create a 2D circle extruded along Z
    #[staticmethod]
    const fn circle_2d(radius: f32, half_height: f32) -> Self {
        Self {
            inner: SdfNode::circle_2d(radius, half_height),
        }
    }

    /// Create a 2D rectangle extruded along Z
    #[staticmethod]
    const fn rect_2d(half_w: f32, half_h: f32, half_height: f32) -> Self {
        Self {
            inner: SdfNode::rect_2d(half_w, half_h, half_height),
        }
    }

    /// Create a 2D line segment extruded along Z
    #[staticmethod]
    const fn segment_2d(
        ax: f32,
        ay: f32,
        bx: f32,
        by: f32,
        thickness: f32,
        half_height: f32,
    ) -> Self {
        Self {
            inner: SdfNode::segment_2d(ax, ay, bx, by, thickness, half_height),
        }
    }

    /// Create a 2D polygon extruded along Z
    #[staticmethod]
    fn polygon_2d(vertices: Vec<(f32, f32)>, half_height: f32) -> Self {
        let verts: Vec<Vec2> = vertices.iter().map(|(x, y)| Vec2::new(*x, *y)).collect();
        Self {
            inner: SdfNode::polygon_2d(verts, half_height),
        }
    }

    /// Create a 2D rounded rectangle extruded along Z
    #[staticmethod]
    const fn rounded_rect_2d(
        half_w: f32,
        half_h: f32,
        round_radius: f32,
        half_height: f32,
    ) -> Self {
        Self {
            inner: SdfNode::rounded_rect_2d(half_w, half_h, round_radius, half_height),
        }
    }

    /// Create a 2D annular (ring) shape extruded along Z
    #[staticmethod]
    const fn annular_2d(outer_radius: f32, thickness: f32, half_height: f32) -> Self {
        Self {
            inner: SdfNode::annular_2d(outer_radius, thickness, half_height),
        }
    }

    /// Evaluate at a single point (GIL released)
    fn eval(&self, py: Python<'_>, x: f32, y: f32, z: f32) -> f32 {
        let inner = &self.inner;
        py.detach(|| crate::eval::eval(inner, Vec3::new(x, y, z)))
    }

    /// Compute analytic gradient at a point (GIL released)
    ///
    /// Returns (gx, gy, gz) gradient vector. For exact SDFs, |g| ≈ 1.
    fn gradient(&self, py: Python<'_>, x: f32, y: f32, z: f32) -> (f32, f32, f32) {
        let inner = &self.inner;
        let g = py.detach(|| crate::eval::eval_gradient(inner, Vec3::new(x, y, z)));
        (g.x, g.y, g.z)
    }

    /// Compute tight AABB for the SDF surface (GIL released, Rayon parallel)
    ///
    /// Returns ((min_x, min_y, min_z), (max_x, max_y, max_z)).
    #[pyo3(signature = (initial_half_size=10.0, bisection_iterations=20, coarse_subdivisions=8))]
    fn tight_aabb(
        &self,
        py: Python<'_>,
        initial_half_size: f32,
        bisection_iterations: u32,
        coarse_subdivisions: u32,
    ) -> ((f32, f32, f32), (f32, f32, f32)) {
        use crate::tight_aabb::{compute_tight_aabb_with_config, TightAabbConfig};
        // Python 引数の validation 失敗時は silent に preset_small へ fallback
        // (Python 側は valid 値のみ渡す前提、fallback は防御的)
        let config =
            TightAabbConfig::try_new(initial_half_size, bisection_iterations, coarse_subdivisions)
                .unwrap_or_else(|_| TightAabbConfig::preset_small());
        let inner = &self.inner;
        let aabb = py.detach(|| compute_tight_aabb_with_config(inner, &config));
        (
            (aabb.min.x, aabb.min.y, aabb.min.z),
            (aabb.max.x, aabb.max.y, aabb.max.z),
        )
    }

    /// Optimize CSG tree by removing identity nodes and merging transforms (GIL released)
    ///
    /// Returns a new optimized SdfNode.
    fn optimize(&self, py: Python<'_>) -> Self {
        let inner = &self.inner;
        let optimized = py.detach(|| crate::optimize::optimize(inner));
        Self { inner: optimized }
    }

    /// Get node count
    fn node_count(&self) -> u32 {
        self.inner.node_count()
    }

    /// Generate GLSL shader code
    #[cfg(feature = "glsl")]
    fn to_glsl(&self) -> String {
        let shader = crate::compiled::GlslShader::transpile(
            &self.inner,
            crate::compiled::GlslTranspileMode::Hardcoded,
        );
        shader.source
    }

    /// Generate HLSL shader code
    #[cfg(feature = "hlsl")]
    fn to_hlsl(&self) -> String {
        let shader = crate::compiled::HlslShader::transpile(
            &self.inner,
            crate::compiled::HlslTranspileMode::Hardcoded,
        );
        shader.source
    }

    /// Generate WGSL shader code
    #[cfg(feature = "gpu")]
    fn to_wgsl(&self) -> String {
        let shader = crate::compiled::WgslShader::transpile(
            &self.inner,
            crate::compiled::TranspileMode::Hardcoded,
        );
        shader.source
    }

    /// Generate BlinkScript (Foundry Nuke Blink Framework) source.
    ///
    /// Returns the `float sdf_eval(float3 p) { ... }` function body only.
    /// To get a complete `ImageComputationKernel`, use [`to_blinkscript_kernel`].
    #[cfg(feature = "blinkscript")]
    fn to_blinkscript(&self) -> String {
        let shader = crate::compiled::BlinkScriptShader::transpile(
            &self.inner,
            crate::compiled::BlinkScriptTranspileMode::Hardcoded,
        );
        shader.source
    }

    /// Generate a complete BlinkScript `ImageComputationKernel` for Nuke.
    ///
    /// * `z` — world-space slice plane sampled at every pixel.
    /// * `bounds` — `(min, max)` cubic world range mapped over the image.
    #[cfg(feature = "blinkscript")]
    #[pyo3(signature = (z = 0.0, bounds = (-2.0, 2.0)))]
    fn to_blinkscript_kernel(&self, z: f32, bounds: (f32, f32)) -> String {
        let shader = crate::compiled::BlinkScriptShader::transpile(
            &self.inner,
            crate::compiled::BlinkScriptTranspileMode::Hardcoded,
        );
        shader.to_kernel(z, bounds)
    }

    // --- Operator overloads for Pythonic DSL ---

    /// `a | b` → union
    fn __or__(&self, other: &Self) -> Self {
        Self {
            inner: self.inner.clone().union(other.inner.clone()),
        }
    }

    /// `a & b` → intersection
    fn __and__(&self, other: &Self) -> Self {
        Self {
            inner: self.inner.clone().intersection(other.inner.clone()),
        }
    }

    /// `a - b` → subtraction
    fn __sub__(&self, other: &Self) -> Self {
        Self {
            inner: self.inner.clone().subtract(other.inner.clone()),
        }
    }

    fn __repr__(&self) -> String {
        format!("SdfNode(nodes={})", self.inner.node_count())
    }
}
