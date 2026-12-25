//! Primitive and 2D constructors for SdfNode
//!
//! Author: Moroya Sakamoto

use glam::{Vec2, Vec3};

use std::sync::Arc;

use super::SdfNode;

impl SdfNode {
    // === Primitive constructors ===

    /// Create a sphere with the given radius
    #[must_use]
    #[inline]
    pub const fn sphere(radius: f32) -> Self {
        Self::Sphere { radius }
    }

    /// A stack of planar closed-loop sections along local Y (levels strictly increasing, at least 2;
    /// per level one or more closed loops in the (x, z) plane of at least 3 vertices). Err on
    /// degenerate input
    pub fn section_stack(levels: Vec<f32>, loops: Vec<Vec<Vec<Vec2>>>) -> Result<Self, String> {
        crate::primitives::SectionStack::new(levels, loops).map(Self::SectionStack)
    }
    /// Closed spline sections stacked along local Y (levels strictly increasing, at least 4; per level
    /// one or more closed uniform cubic B-splines in (x, z), at least 4 control points each); `r0` the
    /// near-field radius and `eps` the bound's slope limit. Err on degenerate input
    pub fn smooth_section_stack(
        levels: Vec<f32>,
        loops: Vec<Vec<Vec<Vec2>>>,
        r0: f32,
        eps: f32,
    ) -> Result<Self, String> {
        crate::primitives::SmoothSectionStack::new(levels, loops, r0, eps)
            .map(Self::SmoothSectionStack)
    }

    /// Create an axis-aligned box with the given **full** dimensions
    /// (`width` × `height` × `depth`; the node stores half of each).
    ///
    /// # Naming hazard
    ///
    /// This is the one box constructor that takes full extents. Both
    /// [`SdfNode::rounded_box`] and the LOL DSL `box3d(hx, hy, hz)` take
    /// **half-extents** — `box3d(20, 20, 3)` in LOL is a 40 × 40 × 6 mm box,
    /// while `SdfNode::box3d(20.0, 20.0, 3.0)` in Rust is 20 × 20 × 3 mm.
    /// Use [`SdfNode::box3d_half_extents`] when you hold half-extents (for
    /// example when porting a LOL expression to Rust) so the intent is
    /// visible at the call site. Neither spelling can change without
    /// breaking published callers, so the difference is documented rather
    /// than unified.
    #[must_use]
    #[inline]
    pub fn box3d(width: f32, height: f32, depth: f32) -> Self {
        Self::Box3d {
            half_extents: Vec3::new(width * 0.5, height * 0.5, depth * 0.5),
        }
    }

    /// Create an axis-aligned box from **half-extents** — the same
    /// convention as [`SdfNode::rounded_box`] and the LOL DSL `box3d`.
    ///
    /// ```
    /// use alice_sdf::types::SdfNode;
    /// // LOL `box3d(20, 10, 1.5)` (40 × 20 × 3 mm) ported to Rust:
    /// let a = SdfNode::box3d_half_extents(20.0, 10.0, 1.5);
    /// let b = SdfNode::box3d(40.0, 20.0, 3.0);
    /// let p = glam::Vec3::new(19.0, 9.0, 1.0);
    /// assert_eq!(alice_sdf::eval::eval(&a, p), alice_sdf::eval::eval(&b, p));
    /// ```
    #[must_use]
    #[inline]
    pub const fn box3d_half_extents(hx: f32, hy: f32, hz: f32) -> Self {
        Self::Box3d {
            half_extents: Vec3::new(hx, hy, hz),
        }
    }

    /// Create a cylinder along Y-axis
    #[must_use]
    #[inline]
    pub fn cylinder(radius: f32, height: f32) -> Self {
        Self::Cylinder {
            radius,
            half_height: height * 0.5,
        }
    }

    /// Create a torus in the XZ plane
    #[must_use]
    #[inline]
    pub const fn torus(major_radius: f32, minor_radius: f32) -> Self {
        Self::Torus {
            major_radius,
            minor_radius,
        }
    }

    /// Create an infinite plane
    #[must_use]
    #[inline]
    pub fn plane(normal: Vec3, distance: f32) -> Self {
        Self::Plane {
            normal: normal.normalize(),
            distance,
        }
    }

    /// Create a capsule between two points
    #[must_use]
    #[inline]
    pub const fn capsule(a: Vec3, b: Vec3, radius: f32) -> Self {
        Self::Capsule {
            point_a: a,
            point_b: b,
            radius,
        }
    }

    /// Create a cone along Y-axis
    #[must_use]
    #[inline]
    pub fn cone(radius: f32, height: f32) -> Self {
        Self::Cone {
            radius,
            half_height: height * 0.5,
        }
    }

    /// Create an ellipsoid with given semi-axis radii
    #[must_use]
    #[inline]
    pub const fn ellipsoid(rx: f32, ry: f32, rz: f32) -> Self {
        Self::Ellipsoid {
            radii: Vec3::new(rx, ry, rz),
        }
    }

    /// Create a rounded cone along Y-axis
    #[must_use]
    #[inline]
    pub fn rounded_cone(r1: f32, r2: f32, height: f32) -> Self {
        Self::RoundedCone {
            r1,
            r2,
            half_height: height * 0.5,
        }
    }

    /// Create a 4-sided pyramid
    #[must_use]
    #[inline]
    pub fn pyramid(height: f32) -> Self {
        Self::Pyramid {
            half_height: height * 0.5,
        }
    }

    /// Create a regular octahedron
    #[must_use]
    #[inline]
    pub const fn octahedron(size: f32) -> Self {
        Self::Octahedron { size }
    }

    /// Create a hexagonal prism along Z: `hex_radius` is the distance from the axis to the flat sides
    /// (the apothem; the corners sit at `2·hex_radius/√3`), `height` the full height
    #[must_use]
    #[inline]
    pub fn hex_prism(hex_radius: f32, height: f32) -> Self {
        Self::HexPrism {
            hex_radius,
            half_height: height * 0.5,
        }
    }

    /// Create a chain link shape
    #[must_use]
    #[inline]
    pub fn link(length: f32, r1: f32, r2: f32) -> Self {
        Self::Link {
            half_length: length * 0.5,
            r1,
            r2,
        }
    }

    /// Create a triangle from three vertices
    #[must_use]
    #[inline]
    pub const fn triangle(a: Vec3, b: Vec3, c: Vec3) -> Self {
        Self::Triangle {
            point_a: a,
            point_b: b,
            point_c: c,
        }
    }

    /// Create a quadratic Bezier curve tube
    #[must_use]
    #[inline]
    pub const fn bezier(a: Vec3, b: Vec3, c: Vec3, radius: f32) -> Self {
        Self::Bezier {
            point_a: a,
            point_b: b,
            point_c: c,
            radius,
        }
    }

    /// Create a rounded box from **half-extents** (`hx`, `hy`, `hz`) and an
    /// edge rounding radius.
    ///
    /// Note the asymmetry with [`SdfNode::box3d`], which takes full
    /// dimensions; see [`SdfNode::box3d_half_extents`] for the half-extent
    /// spelling of the plain box.
    #[must_use]
    #[inline]
    pub const fn rounded_box(hx: f32, hy: f32, hz: f32, round_radius: f32) -> Self {
        Self::RoundedBox {
            half_extents: Vec3::new(hx, hy, hz),
            round_radius,
        }
    }

    /// Create a capped cone (frustum)
    #[must_use]
    #[inline]
    pub fn capped_cone(height: f32, r1: f32, r2: f32) -> Self {
        Self::CappedCone {
            half_height: height * 0.5,
            r1,
            r2,
        }
    }

    /// Create a capped torus (arc)
    #[must_use]
    #[inline]
    pub const fn capped_torus(major_radius: f32, minor_radius: f32, cap_angle: f32) -> Self {
        Self::CappedTorus {
            major_radius,
            minor_radius,
            cap_angle,
        }
    }

    /// Create a rounded cylinder
    #[must_use]
    #[inline]
    pub fn rounded_cylinder(radius: f32, round_radius: f32, height: f32) -> Self {
        Self::RoundedCylinder {
            radius,
            round_radius,
            half_height: height * 0.5,
        }
    }

    /// Create a triangular prism
    #[must_use]
    #[inline]
    pub fn triangular_prism(width: f32, depth: f32) -> Self {
        Self::TriangularPrism {
            width,
            half_depth: depth * 0.5,
        }
    }

    /// Create a cut sphere
    #[must_use]
    #[inline]
    pub const fn cut_sphere(radius: f32, cut_height: f32) -> Self {
        Self::CutSphere { radius, cut_height }
    }

    /// Create a cut hollow sphere
    #[must_use]
    #[inline]
    pub const fn cut_hollow_sphere(radius: f32, cut_height: f32, thickness: f32) -> Self {
        Self::CutHollowSphere {
            radius,
            cut_height,
            thickness,
        }
    }

    /// Create a Death Star shape
    #[must_use]
    #[inline]
    pub const fn death_star(ra: f32, rb: f32, d: f32) -> Self {
        Self::DeathStar { ra, rb, d }
    }

    /// Create a solid angle
    #[must_use]
    #[inline]
    pub const fn solid_angle(angle: f32, radius: f32) -> Self {
        Self::SolidAngle { angle, radius }
    }

    /// Create a rhombus
    #[must_use]
    #[inline]
    pub fn rhombus(la: f32, lb: f32, height: f32, round_radius: f32) -> Self {
        Self::Rhombus {
            la,
            lb,
            half_height: height * 0.5,
            round_radius,
        }
    }

    /// Create a horseshoe shape
    #[must_use]
    #[inline]
    pub fn horseshoe(angle: f32, radius: f32, length: f32, width: f32, thickness: f32) -> Self {
        Self::Horseshoe {
            angle,
            radius,
            half_length: length * 0.5,
            width,
            thickness,
        }
    }

    /// Create a 3D vesica
    #[must_use]
    #[inline]
    pub fn vesica(radius: f32, dist: f32) -> Self {
        Self::Vesica {
            radius,
            half_dist: dist * 0.5,
        }
    }

    /// Create an infinite cylinder
    #[must_use]
    #[inline]
    pub const fn infinite_cylinder(radius: f32) -> Self {
        Self::InfiniteCylinder { radius }
    }

    /// Create an infinite cone
    #[must_use]
    #[inline]
    pub const fn infinite_cone(angle: f32) -> Self {
        Self::InfiniteCone { angle }
    }

    /// Create a gyroid surface
    #[must_use]
    #[inline]
    pub const fn gyroid(scale: f32, thickness: f32) -> Self {
        Self::Gyroid { scale, thickness }
    }

    /// Polar sections swept along a spline axis, both ends flat (see [`crate::primitives::loft`]).
    ///
    /// # Errors
    /// See [`SdfNode::loft_capped`]
    pub fn loft(
        axis: Vec<Vec3>,
        up: Vec3,
        harmonics: u32,
        rows: Vec<Vec<f32>>,
    ) -> Result<Self, crate::primitives::loft::LoftError> {
        Self::loft_capped(axis, up, harmonics, rows, [0.0, 0.0])
    }

    /// Polar sections swept along a spline axis, each end flat (`0`) or closed by a dome of that
    /// height (see [`crate::primitives::loft`]).
    ///
    /// # Errors
    /// Fewer than 2 axis points or 2 rows, a row that is not `2K + 1` long, more than
    /// [`crate::primitives::loft::MAX_HARMONICS`] harmonics, a non-finite value, a negative cap
    /// height, `up` parallel to the axis, a section whose radius reaches 0, or sections wider than
    /// the axis's radius of curvature
    pub fn loft_capped(
        axis: Vec<Vec3>,
        up: Vec3,
        harmonics: u32,
        rows: Vec<Vec<f32>>,
        caps: [f32; 2],
    ) -> Result<Self, crate::primitives::loft::LoftError> {
        let (rows, bounds) = crate::primitives::loft::validate(&axis, up, harmonics, &rows, caps)?;
        Ok(Self::Loft {
            axis,
            up,
            harmonics,
            rows,
            caps,
            bounds: Box::new(bounds),
        })
    }

    /// [`SdfNode::loft_capped`] on an axis of exactly two points, with options.
    ///
    /// [`LoftOption::NearField`](crate::primitives::loft::LoftOption::NearField) with `w` keeps the loft's
    /// own field, with one divisor, out to the distance `w` from its surface: every outside point no
    /// farther than `w` reads it, and only beyond does the far bound take over. The slope is at most 1
    /// everywhere, and no value is above the distance.
    ///
    /// # Errors
    /// As [`SdfNode::loft_capped`]; an axis of more than two points, also when they lie on one line; no
    /// option, or one given twice; a near field distance that is not finite and above 0
    pub fn loft_with_options(
        axis: Vec<Vec3>,
        up: Vec3,
        harmonics: u32,
        rows: Vec<Vec<f32>>,
        caps: [f32; 2],
        options: Vec<crate::primitives::loft::LoftOption>,
    ) -> Result<Self, crate::primitives::loft::LoftError> {
        let (rows, bounds) = crate::primitives::loft::validate_with_options(
            &axis, up, harmonics, &rows, caps, &options,
        )?;
        Ok(Self::LoftWithOptions {
            axis,
            up,
            harmonics,
            rows,
            caps,
            bounds: Box::new(bounds),
            options,
        })
    }

    /// Curve sections swept along a spline axis, both ends flat: each row is the control points of
    /// a closed counter-clockwise periodic uniform cubic B-spline in the frame's plane (see
    /// [`crate::primitives::loft`]).
    ///
    /// # Errors
    /// Fewer than 2 axis points or 2 rows, rows of different lengths or fewer than 4 (more than
    /// [`crate::primitives::loft::MAX_CONTROL_POINTS`]) control points, a clockwise section, a
    /// non-finite value, `up` parallel to the axis, or sections wider than the axis's radius of
    /// curvature
    pub fn loft_curves(
        axis: Vec<Vec3>,
        up: Vec3,
        rows: Vec<Vec<glam::Vec2>>,
    ) -> Result<Self, crate::primitives::loft::LoftError> {
        let m = rows.first().map_or(0, Vec::len);
        Self::loft_curves_knots(axis, up, (0..=m).map(|i| i as f32).collect(), rows)
    }

    /// As [`SdfNode::loft_curves`], on a non-uniform periodic knot vector `K0 … KM` (strictly rising,
    /// `M + 1` values, shared by every row): span `j` runs from `Kj` to `K(j+1)`, the knots repeat
    /// with period `KM − K0`.
    ///
    /// # Errors
    /// As [`SdfNode::loft_curves`], and knots that are not `M + 1` finite strictly rising values
    pub fn loft_curves_knots(
        axis: Vec<Vec3>,
        up: Vec3,
        knots: Vec<f32>,
        rows: Vec<Vec<glam::Vec2>>,
    ) -> Result<Self, crate::primitives::loft::LoftError> {
        Self::loft_curves_knots_capped(axis, up, knots, rows, [[0.0; 3]; 2])
    }

    /// As [`SdfNode::loft_curves`], each end closed by a cap `[H, o_u, o_v]` (height H; 0 = flat): the end
    /// section eroded toward its deepest point by `w (1 − √(1 − (h/H)²))` and sheared by `o h/H` (the
    /// apex offset in the end frame), see [`crate::primitives::loft`].
    ///
    /// # Errors
    /// As [`SdfNode::loft_curves`], a negative cap height, a non-finite offset, or a capped end section
    /// with no interior
    pub fn loft_curves_capped(
        axis: Vec<Vec3>,
        up: Vec3,
        rows: Vec<Vec<glam::Vec2>>,
        caps: [[f32; 3]; 2],
    ) -> Result<Self, crate::primitives::loft::LoftError> {
        let m = rows.first().map_or(0, Vec::len);
        Self::loft_curves_knots_capped(axis, up, (0..=m).map(|i| i as f32).collect(), rows, caps)
    }

    /// As [`SdfNode::loft_curves_knots`] with caps (see [`SdfNode::loft_curves_capped`]).
    ///
    /// # Errors
    /// As [`SdfNode::loft_curves_knots`] and [`SdfNode::loft_curves_capped`]
    pub fn loft_curves_knots_capped(
        axis: Vec<Vec3>,
        up: Vec3,
        knots: Vec<f32>,
        rows: Vec<Vec<glam::Vec2>>,
        caps: [[f32; 3]; 2],
    ) -> Result<Self, crate::primitives::loft::LoftError> {
        let section_points = rows.first().map_or(0, Vec::len) as u32;
        let (points, bounds) =
            crate::primitives::loft::validate_curves(&axis, up, &knots, &rows, caps)?;
        Ok(Self::LoftCurves {
            axis,
            up,
            section_points,
            points,
            knots,
            caps,
            bounds: Box::new(bounds),
        })
    }

    /// Create the ball of a weighted norm.
    ///
    /// `(0, 1, 0)` gives a sphere, `(0, 0, 1)` a cube, `(1, 0, 0)` an
    /// octahedron. Taking a validated
    /// [`MetricWeights`](alice_det_math::metric::MetricWeights) is what keeps
    /// a non-metric (a negative weight, whose unit ball is not convex) out of
    /// the tree.
    #[must_use]
    #[inline]
    pub const fn metric_ball(radius: f32, weights: alice_det_math::metric::MetricWeights) -> Self {
        let (w_l1, w_l2, w_linf) = weights.weights();
        Self::MetricBall {
            radius,
            w_l1,
            w_l2,
            w_linf,
        }
    }

    /// Blend two fields over a spherical skin: `inner` within `radius` of
    /// `center`, `outer` beyond `radius + skin`, smoothly joined between.
    ///
    /// Outside the bubble the result is `outer` bit for bit, so a bubble is
    /// a local edit of the world and nothing else.
    #[must_use]
    #[inline]
    pub fn metric_blend(inner: Self, outer: Self, center: Vec3, radius: f32, skin: f32) -> Self {
        Self::MetricBlend {
            inner: Arc::new(inner),
            outer: Arc::new(outer),
            center,
            radius,
            skin,
        }
    }

    /// Create a 3D heart
    #[must_use]
    #[inline]
    pub const fn heart(size: f32) -> Self {
        Self::Heart { size }
    }

    /// Create a tube (hollow cylinder) along Y-axis
    #[must_use]
    #[inline]
    pub fn tube(outer_radius: f32, thickness: f32, height: f32) -> Self {
        Self::Tube {
            outer_radius,
            thickness,
            half_height: height * 0.5,
        }
    }

    /// Create a barrel along Y-axis
    #[must_use]
    #[inline]
    pub fn barrel(radius: f32, height: f32, bulge: f32) -> Self {
        Self::Barrel {
            radius,
            half_height: height * 0.5,
            bulge,
        }
    }

    /// Create a diamond (bipyramid)
    #[must_use]
    #[inline]
    pub fn diamond(radius: f32, height: f32) -> Self {
        Self::Diamond {
            radius,
            half_height: height * 0.5,
        }
    }

    /// Create a chamfered cube
    #[must_use]
    #[inline]
    pub fn chamfered_cube(width: f32, height: f32, depth: f32, chamfer: f32) -> Self {
        Self::ChamferedCube {
            half_extents: Vec3::new(width * 0.5, height * 0.5, depth * 0.5),
            chamfer,
        }
    }

    /// Create a Schwarz P surface
    #[must_use]
    #[inline]
    pub const fn schwarz_p(scale: f32, thickness: f32) -> Self {
        Self::SchwarzP { scale, thickness }
    }

    /// Create a superellipsoid
    #[must_use]
    #[inline]
    pub fn superellipsoid(width: f32, height: f32, depth: f32, e1: f32, e2: f32) -> Self {
        Self::Superellipsoid {
            half_extents: Vec3::new(width * 0.5, height * 0.5, depth * 0.5),
            e1,
            e2,
        }
    }

    /// Create a rounded X shape
    #[must_use]
    #[inline]
    pub fn rounded_x(width: f32, round_radius: f32, height: f32) -> Self {
        Self::RoundedX {
            width,
            round_radius,
            half_height: height * 0.5,
        }
    }

    /// Create a pie (sector) shape
    #[must_use]
    #[inline]
    pub fn pie(angle: f32, radius: f32, height: f32) -> Self {
        Self::Pie {
            angle,
            radius,
            half_height: height * 0.5,
        }
    }

    /// Create a trapezoid prism
    #[must_use]
    #[inline]
    pub fn trapezoid(r1: f32, r2: f32, trap_height: f32, depth: f32) -> Self {
        Self::Trapezoid {
            r1,
            r2,
            trap_height: trap_height * 0.5,
            half_depth: depth * 0.5,
        }
    }

    /// Create a parallelogram prism
    #[must_use]
    #[inline]
    pub fn parallelogram(width: f32, para_height: f32, skew: f32, depth: f32) -> Self {
        Self::Parallelogram {
            width,
            para_height: para_height * 0.5,
            skew,
            half_depth: depth * 0.5,
        }
    }

    /// Create a tunnel shape
    #[must_use]
    #[inline]
    pub fn tunnel(width: f32, height_2d: f32, depth: f32) -> Self {
        Self::Tunnel {
            width,
            height_2d,
            half_depth: depth * 0.5,
        }
    }

    /// Create an uneven capsule prism
    #[must_use]
    #[inline]
    pub fn uneven_capsule(r1: f32, r2: f32, cap_height: f32, depth: f32) -> Self {
        Self::UnevenCapsule {
            r1,
            r2,
            cap_height: cap_height * 0.5,
            half_depth: depth * 0.5,
        }
    }

    /// Create an egg shape
    #[must_use]
    #[inline]
    pub const fn egg(ra: f32, rb: f32) -> Self {
        Self::Egg { ra, rb }
    }

    /// Create an arc shape (thick ring sector)
    #[must_use]
    pub fn arc_shape(aperture: f32, radius: f32, thickness: f32, height: f32) -> Self {
        Self::ArcShape {
            aperture,
            radius,
            thickness,
            half_height: height * 0.5,
        }
    }

    /// Create a moon (crescent) shape
    #[must_use]
    pub fn moon(d: f32, ra: f32, rb: f32, height: f32) -> Self {
        Self::Moon {
            d,
            ra,
            rb,
            half_height: height * 0.5,
        }
    }

    /// Create a cross (plus) shape
    #[must_use]
    pub fn cross_shape(length: f32, thickness: f32, round_radius: f32, height: f32) -> Self {
        Self::CrossShape {
            length,
            thickness,
            round_radius,
            half_height: height * 0.5,
        }
    }

    /// Create a blobby cross (organic) shape
    #[must_use]
    pub fn blobby_cross(size: f32, height: f32) -> Self {
        Self::BlobbyCross {
            size,
            half_height: height * 0.5,
        }
    }

    /// Create a parabola segment
    #[must_use]
    pub fn parabola_segment(width: f32, para_height: f32, depth: f32) -> Self {
        Self::ParabolaSegment {
            width,
            para_height,
            half_depth: depth * 0.5,
        }
    }

    /// Create a regular N-sided polygon prism
    #[must_use]
    pub fn regular_polygon(radius: f32, n_sides: u32, height: f32) -> Self {
        Self::RegularPolygon {
            radius,
            n_sides: n_sides as f32,
            half_height: height * 0.5,
        }
    }

    /// Create a star polygon prism
    #[must_use]
    pub fn star_polygon(radius: f32, n_points: u32, m: f32, height: f32) -> Self {
        Self::StarPolygon {
            radius,
            n_points: n_points as f32,
            m,
            half_height: height * 0.5,
        }
    }

    /// Create a staircase shape
    ///
    /// A count over [`crate::primitives::MAX_STAIR_STEPS`] is outside the staircase contract and is refused where
    /// the tree is used (compile, GPU evaluators, loading a stored tree); [`Self::try_stairs`] refuses it here.
    #[must_use]
    #[deprecated(
        note = "use SdfNode::try_stairs, which refuses a step count over primitives::MAX_STAIR_STEPS"
    )]
    pub fn stairs(step_width: f32, step_height: f32, n_steps: u32, depth: f32) -> Self {
        Self::Stairs {
            step_width,
            step_height,
            n_steps: n_steps as f32,
            half_depth: depth * 0.5,
        }
    }

    /// Create a staircase shape of at most [`crate::primitives::MAX_STAIR_STEPS`] steps
    ///
    /// # Errors
    ///
    /// [`crate::primitives::StairsError::TooManySteps`] for a count over the maximum.
    pub fn try_stairs(
        step_width: f32,
        step_height: f32,
        n_steps: u32,
        depth: f32,
    ) -> Result<Self, crate::primitives::StairsError> {
        let n = n_steps as f32;
        crate::primitives::check_stair_steps(n)?;
        Ok(Self::Stairs {
            step_width,
            step_height,
            n_steps: n,
            half_depth: depth * 0.5,
        })
    }

    /// Create a helix (spiral tube)
    #[must_use]
    pub fn helix(major_r: f32, minor_r: f32, pitch: f32, height: f32) -> Self {
        Self::Helix {
            major_r,
            minor_r,
            pitch,
            half_height: height * 0.5,
        }
    }

    /// Create a regular tetrahedron
    #[must_use]
    #[inline]
    pub const fn tetrahedron(size: f32) -> Self {
        Self::Tetrahedron { size }
    }

    /// Create a regular dodecahedron
    #[must_use]
    #[inline]
    pub const fn dodecahedron(radius: f32) -> Self {
        Self::Dodecahedron { radius }
    }

    /// Create a regular icosahedron
    #[must_use]
    #[inline]
    pub const fn icosahedron(radius: f32) -> Self {
        Self::Icosahedron { radius }
    }

    /// Create a truncated octahedron
    #[must_use]
    #[inline]
    pub const fn truncated_octahedron(radius: f32) -> Self {
        Self::TruncatedOctahedron { radius }
    }

    /// Create a truncated icosahedron (soccer ball)
    #[must_use]
    #[inline]
    pub const fn truncated_icosahedron(radius: f32) -> Self {
        Self::TruncatedIcosahedron { radius }
    }

    /// Create a box frame (wireframe box)
    #[must_use]
    #[inline]
    pub const fn box_frame(half_extents: Vec3, edge: f32) -> Self {
        Self::BoxFrame { half_extents, edge }
    }

    /// Create a diamond surface (TPMS)
    #[must_use]
    #[inline]
    pub const fn diamond_surface(scale: f32, thickness: f32) -> Self {
        Self::DiamondSurface { scale, thickness }
    }

    /// Create a neovius surface (TPMS)
    #[must_use]
    #[inline]
    pub const fn neovius(scale: f32, thickness: f32) -> Self {
        Self::Neovius { scale, thickness }
    }

    /// Create a lidinoid surface (TPMS)
    #[must_use]
    #[inline]
    pub const fn lidinoid(scale: f32, thickness: f32) -> Self {
        Self::Lidinoid { scale, thickness }
    }

    /// Create an IWP surface (TPMS)
    #[must_use]
    #[inline]
    pub const fn iwp(scale: f32, thickness: f32) -> Self {
        Self::IWP { scale, thickness }
    }

    /// Create an FRD surface (TPMS)
    #[must_use]
    #[inline]
    pub const fn frd(scale: f32, thickness: f32) -> Self {
        Self::FRD { scale, thickness }
    }

    /// Create a Fischer-Koch S surface (TPMS)
    #[must_use]
    #[inline]
    pub const fn fischer_koch_s(scale: f32, thickness: f32) -> Self {
        Self::FischerKochS { scale, thickness }
    }

    /// Create a PMY surface (TPMS)
    #[must_use]
    #[inline]
    pub const fn pmy(scale: f32, thickness: f32) -> Self {
        Self::PMY { scale, thickness }
    }

    // === 2D Primitive constructors ===

    /// Create a 2D circle extruded along Z
    #[must_use]
    #[inline]
    pub const fn circle_2d(radius: f32, half_height: f32) -> Self {
        Self::Circle2D {
            radius,
            half_height,
        }
    }

    /// Create a 2D rectangle extruded along Z
    #[must_use]
    #[inline]
    pub const fn rect_2d(half_w: f32, half_h: f32, half_height: f32) -> Self {
        Self::Rect2D {
            half_extents: Vec2::new(half_w, half_h),
            half_height,
        }
    }

    /// Create a 2D line segment extruded along Z
    #[must_use]
    #[inline]
    pub const fn segment_2d(
        ax: f32,
        ay: f32,
        bx: f32,
        by: f32,
        thickness: f32,
        half_height: f32,
    ) -> Self {
        Self::Segment2D {
            a: Vec2::new(ax, ay),
            b: Vec2::new(bx, by),
            thickness,
            half_height,
        }
    }

    /// Create a 2D polygon extruded along Z
    #[must_use]
    #[inline]
    pub const fn polygon_2d(vertices: Vec<Vec2>, half_height: f32) -> Self {
        Self::Polygon2D {
            vertices,
            half_height,
        }
    }

    /// A closed curve through `points` (a uniform closed Catmull-Rom spline) sampled to a polygon of
    /// `per_span` vertices per span, extruded along Z. Every `per_span`-th vertex is a control point,
    /// exactly. The distance is the polygon's (exact for the polygon, any concavity), so it reads the
    /// spline to within the sampling chord error.
    ///
    /// # Errors
    /// Fewer than 3 points, `per_span` of 0, or a non-finite point
    pub fn polygon_2d_closed_spline(
        points: &[Vec2],
        per_span: u32,
        half_height: f32,
    ) -> Result<Self, String> {
        if points.len() < 3 {
            return Err(format!(
                "a closed spline needs 3 points or more, it has {}",
                points.len()
            ));
        }
        if per_span == 0 {
            return Err("per_span must be 1 or more".into());
        }
        if !points.iter().all(|p| p.is_finite()) {
            return Err("every point must be finite".into());
        }
        let n = points.len();
        let mut vertices = Vec::with_capacity(n * per_span as usize);
        for i in 0..n {
            let a = points[(i + n - 1) % n];
            let b = points[i];
            let c = points[(i + 1) % n];
            let d = points[(i + 2) % n];
            for k in 0..per_span {
                let t = k as f32 / per_span as f32;
                let t2 = t * t;
                let t3 = t2 * t;
                vertices.push(
                    0.5 * (2.0 * b
                        + (c - a) * t
                        + (2.0 * a - 5.0 * b + 4.0 * c - d) * t2
                        + (-a + 3.0 * b - 3.0 * c + d) * t3),
                );
            }
        }
        Ok(Self::Polygon2D {
            vertices,
            half_height,
        })
    }

    /// Create a 2D rounded rectangle extruded along Z
    #[must_use]
    #[inline]
    pub const fn rounded_rect_2d(
        half_w: f32,
        half_h: f32,
        round_radius: f32,
        half_height: f32,
    ) -> Self {
        Self::RoundedRect2D {
            half_extents: Vec2::new(half_w, half_h),
            round_radius,
            half_height,
        }
    }

    /// Create a 2D annular (ring) shape extruded along Z
    #[must_use]
    #[inline]
    pub const fn annular_2d(outer_radius: f32, thickness: f32, half_height: f32) -> Self {
        Self::Annular2D {
            outer_radius,
            thickness,
            half_height,
        }
    }
}
