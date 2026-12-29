//! Core types for ALICE-SDF
//!
//! Defines the SdfNode tree structure and related types.
//!
//! Author: Moroya Sakamoto

use glam::{Quat, Vec2, Vec3};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

mod constructors;
mod containers;
mod drop;
mod modifiers;
mod operations;
mod transforms;

pub use crate::modifiers::{
    HeightAxis, RotationByHeight, RotationByHeightError, TwistStop, TwistStopError,
};
pub use crate::operations::{
    BranchCleft, BranchFade, BranchJoin, BranchJoinError, BranchSide, BranchSwell,
};
pub use crate::primitives::{
    BarDivisor, BarRadii, BentLine, BentSectionStack, BentSectionStackData, BentSectionStackError,
    ProfiledBar, ProfiledBarError, SectionRow, SoftFar,
};
pub use containers::{Aabb, Hit, Ray, SdfMetadata, SdfTree};

/// Category of an SDF node variant
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SdfCategory {
    /// Leaf geometry nodes (spheres, boxes, cylinders, etc.)
    Primitive,
    /// Boolean and blending operations (union, intersection, smooth union, etc.)
    Operation,
    /// Spatial transform nodes (translate, rotate, scale, etc.)
    Transform,
    /// Surface and domain modifiers (twist, bend, shell, etc.)
    Modifier,
}

impl SdfCategory {
    /// Number of SdfNode variants in this category
    ///
    /// Checked against one node per variant by
    /// `tests/test_node_backend_matrix.rs::category_counts_match_one_node_per_variant`.
    pub const fn count(self) -> u32 {
        match self {
            Self::Primitive => 80,
            Self::Operation => 28,
            Self::Transform => 9,
            Self::Modifier => 29,
        }
    }

    /// Total number of all SdfNode variants
    pub const fn total() -> u32 {
        Self::Primitive.count()
            + Self::Operation.count()
            + Self::Transform.count()
            + Self::Modifier.count()
    }
}

/// serde default for `SdfNode::Taper::reach` (files written before 2.0).
const fn taper_reach_unknown() -> [f32; 2] {
    [f32::INFINITY; 2]
}

/// Signed Distance Function Node
///
/// Represents a node in the SDF tree. Each node can be:
/// - A primitive shape (sphere, box, etc.)
/// - An operation combining two shapes (union, intersection, etc.)
/// - A transform applied to a child node
/// - A modifier deforming a child node
#[derive(Debug, Clone, Serialize, Deserialize)]
// 4.0.0: variant の追加は破壊的変更なので、これ以降の primitive 追加を minor
// で出せるように宣言する。downstream の `match` には wildcard arm が必要。
#[non_exhaustive]
pub enum SdfNode {
    // === Primitives ===
    /// Sphere with radius
    Sphere {
        /// Sphere radius
        radius: f32,
    },

    /// Axis-aligned box with half-extents
    Box3d {
        /// Half-extents along each axis
        half_extents: Vec3,
    },

    /// Cylinder along Y-axis with radius and half-height
    Cylinder {
        /// Cylinder radius
        radius: f32,
        /// Half the cylinder height
        half_height: f32,
    },

    /// Torus in XZ plane with major and minor radius
    Torus {
        /// Distance from center to tube center
        major_radius: f32,
        /// Tube radius
        minor_radius: f32,
    },

    /// Infinite plane with normal and distance from origin
    Plane {
        /// Plane normal direction
        normal: Vec3,
        /// Signed distance from origin along normal
        distance: f32,
    },

    /// Capsule between two points with radius
    Capsule {
        /// First endpoint
        point_a: Vec3,
        /// Second endpoint
        point_b: Vec3,
        /// Capsule radius
        radius: f32,
    },

    /// Cone along Y-axis with base radius and half-height
    Cone {
        /// Base radius
        radius: f32,
        /// Half the cone height
        half_height: f32,
    },

    /// Ellipsoid with semi-axis radii
    Ellipsoid {
        /// Semi-axis radii (x, y, z)
        radii: Vec3,
    },

    /// Rounded cone along Y-axis with bottom radius r1, top radius r2
    RoundedCone {
        /// Bottom sphere radius
        r1: f32,
        /// Top sphere radius
        r2: f32,
        /// Half the cone height
        half_height: f32,
    },

    /// 4-sided pyramid with square base (side=1) centered at origin
    Pyramid {
        /// Half the pyramid height
        half_height: f32,
    },

    /// Regular octahedron centered at origin
    Octahedron {
        /// Distance from center to vertex
        size: f32,
    },

    /// Hexagonal prism centered at origin
    HexPrism {
        /// Distance from the Z axis to the hexagon's flat sides (the apothem): the sides lie at
        /// `y = ±hex_radius` and their turns by ±60°, the corners at `2·hex_radius/√3`
        hex_radius: f32,
        /// Half the prism height
        half_height: f32,
    },

    /// Chain link shape centered at origin
    Link {
        /// Half the straight section length
        half_length: f32,
        /// Major radius (center to tube center)
        r1: f32,
        /// Minor radius (tube thickness)
        r2: f32,
    },

    /// Triangle defined by three vertices (unsigned distance)
    Triangle {
        /// First vertex
        point_a: Vec3,
        /// Second vertex
        point_b: Vec3,
        /// Third vertex
        point_c: Vec3,
    },

    /// Quadratic Bezier curve with radius (tube around curve)
    Bezier {
        /// Start point
        point_a: Vec3,
        /// Control point
        point_b: Vec3,
        /// End point
        point_c: Vec3,
        /// Tube radius
        radius: f32,
    },

    /// Box with rounded edges
    RoundedBox {
        /// Half-extents (before rounding)
        half_extents: Vec3,
        /// Edge rounding radius
        round_radius: f32,
    },

    /// Capped cone (frustum) along Y-axis
    CappedCone {
        /// Half the cone height
        half_height: f32,
        /// Bottom radius
        r1: f32,
        /// Top radius
        r2: f32,
    },

    /// Partial torus (arc) in XZ plane
    CappedTorus {
        /// Distance from center to tube center
        major_radius: f32,
        /// Tube radius
        minor_radius: f32,
        /// Half opening angle (radians)
        cap_angle: f32,
    },

    /// Cylinder with rounded edges along Y-axis
    RoundedCylinder {
        /// Cylinder radius
        radius: f32,
        /// Edge rounding radius
        round_radius: f32,
        /// Half the cylinder height
        half_height: f32,
    },

    /// Equilateral triangular prism along Z-axis
    TriangularPrism {
        /// Half-width of the triangle cross-section
        width: f32,
        /// Half the prism depth along Z
        half_depth: f32,
    },

    /// Sphere with a planar cut
    CutSphere {
        /// Sphere radius
        radius: f32,
        /// Y height of the cut plane
        cut_height: f32,
    },

    /// Hollow sphere shell with a planar cut
    CutHollowSphere {
        /// Sphere radius
        radius: f32,
        /// Y height of the cut plane
        cut_height: f32,
        /// Shell thickness
        thickness: f32,
    },

    /// Death Star: sphere with spherical indentation
    DeathStar {
        /// Main sphere radius
        ra: f32,
        /// Carving sphere radius
        rb: f32,
        /// Distance between sphere centers
        d: f32,
    },

    /// Solid angle (cone sector)
    SolidAngle {
        /// Half-angle in radians
        angle: f32,
        /// Bounding radius
        radius: f32,
    },

    /// 3D rhombus (diamond shape)
    Rhombus {
        /// Half-diagonal along X
        la: f32,
        /// Half-diagonal along Z
        lb: f32,
        /// Half-height along Y
        half_height: f32,
        /// Edge rounding
        round_radius: f32,
    },

    /// Horseshoe (U-shape)
    Horseshoe {
        /// Opening half-angle (radians)
        angle: f32,
        /// Ring radius
        radius: f32,
        /// Straight extension half-length
        half_length: f32,
        /// Cross-section half-width
        width: f32,
        /// Cross-section half-thickness
        thickness: f32,
    },

    /// 3D vesica (lens shape, revolved)
    Vesica {
        /// Arc radius
        radius: f32,
        /// Half distance between arc centers
        half_dist: f32,
    },

    /// Infinite cylinder along Y-axis
    InfiniteCylinder {
        /// Cylinder radius
        radius: f32,
    },

    /// Infinite cone along Y-axis
    InfiniteCone {
        /// Half-angle in radians
        angle: f32,
    },

    /// Gyroid triply-periodic minimal surface
    Gyroid {
        /// Spatial frequency
        scale: f32,
        /// Shell half-thickness
        thickness: f32,
    },

    /// Ball of a weighted norm — `w₁‖p‖₁ + w₂‖p‖₂ + w∞‖p‖∞ − radius`.
    ///
    /// The three weights choose the shape: `(0, 1, 0)` is a sphere,
    /// `(0, 0, 1)` a cube, `(1, 0, 0)` an octahedron, and anything in
    /// between a convex blend of those unit balls. They are non-negative and
    /// not all zero — [`SdfNode::metric_ball`] takes a validated
    /// `MetricWeights`, which is the only way to build one.
    MetricBall {
        /// Radius in the ball's own metric.
        radius: f32,
        /// Weight of `‖·‖₁` (octahedral).
        w_l1: f32,
        /// Weight of `‖·‖₂` (Euclidean).
        w_l2: f32,
        /// Weight of `‖·‖∞` (cubic).
        w_linf: f32,
    },

    /// Two fields blended over a spherical skin — the inner field inside a
    /// bubble, the outer one beyond it, smoothly joined across the skin.
    ///
    /// Inside `radius` the result is the inner field *exactly*, beyond
    /// `radius + skin` the outer one *exactly* (the blend weight is exactly
    /// 0 and 1 there, and the interpolation is endpoint-exact), so placing a
    /// bubble never perturbs the world outside it.
    ///
    /// The blend of two unrelated fields is not a distance function: across
    /// the skin the gradient picks up `|f_in − f_out| · |∇w|`, which no
    /// static bound can know, so
    /// [`eval_lipschitz`](crate::interval::eval_lipschitz) reports infinity
    /// for it. Use [`measure_tension`](crate::measure::measure_tension) over
    /// the skin to find out what it actually does.
    MetricBlend {
        /// Field inside the bubble.
        inner: Arc<Self>,
        /// Field outside it.
        outer: Arc<Self>,
        /// Bubble centre.
        center: Vec3,
        /// Radius at which the skin starts.
        radius: f32,
        /// Skin width; the blend spans `[radius, radius + skin]`.
        skin: f32,
    },

    /// 3D heart shape (revolved contour)
    Heart {
        /// Overall size
        size: f32,
    },

    /// Hollow cylinder (tube/pipe) along Y-axis
    Tube {
        /// Radius of the tube center-line
        outer_radius: f32,
        /// Half-wall thickness
        thickness: f32,
        /// Half the tube height
        half_height: f32,
    },

    /// Cylinder with parabolic radial bulge along Y-axis
    Barrel {
        /// Base radius at caps
        radius: f32,
        /// Half the barrel height
        half_height: f32,
        /// Additional radius at the middle
        bulge: f32,
    },

    /// Bipyramid (double-cone) with revolution symmetry
    Diamond {
        /// Equator radius
        radius: f32,
        /// Half the total height
        half_height: f32,
    },

    /// Box with chamfered (beveled) edges
    ChamferedCube {
        /// Half-extents along each axis
        half_extents: Vec3,
        /// Chamfer amount
        chamfer: f32,
    },

    /// Schwarz P triply-periodic minimal surface
    SchwarzP {
        /// Spatial frequency
        scale: f32,
        /// Shell half-thickness
        thickness: f32,
    },

    /// Generalized ellipsoid (sphere-box morph)
    Superellipsoid {
        /// Semi-axis radii
        half_extents: Vec3,
        /// North-south roundness
        e1: f32,
        /// East-west roundness
        e2: f32,
    },

    /// Rounded X shape extruded along Y-axis
    RoundedX {
        /// Arm length
        width: f32,
        /// Rounding radius
        round_radius: f32,
        /// Half the extrusion height
        half_height: f32,
    },

    /// Pie (sector) shape extruded along Y-axis
    Pie {
        /// Half opening angle in radians
        angle: f32,
        /// Pie radius
        radius: f32,
        /// Half the extrusion height
        half_height: f32,
    },

    /// Trapezoid prism in XY plane, extruded along Z
    Trapezoid {
        /// Half-width at bottom
        r1: f32,
        /// Half-width at top
        r2: f32,
        /// Half-height of the 2D trapezoid
        trap_height: f32,
        /// Half the extrusion depth along Z
        half_depth: f32,
    },

    /// Parallelogram prism in XY plane, extruded along Z
    Parallelogram {
        /// Half-width
        width: f32,
        /// Half-height
        para_height: f32,
        /// Horizontal skew
        skew: f32,
        /// Half the extrusion depth along Z
        half_depth: f32,
    },

    /// Tunnel (arch opening) in XY plane, extruded along Z
    Tunnel {
        /// Half-width of the tunnel
        width: f32,
        /// Height of the 2D tunnel opening
        height_2d: f32,
        /// Half the extrusion depth along Z
        half_depth: f32,
    },

    /// Uneven capsule prism in XY plane, extruded along Z
    UnevenCapsule {
        /// Bottom circle radius
        r1: f32,
        /// Top circle radius
        r2: f32,
        /// Half-height between circle centers
        cap_height: f32,
        /// Half the extrusion depth along Z
        half_depth: f32,
    },

    /// Egg shape (revolution body) around Y-axis
    Egg {
        /// Overall size / base radius
        ra: f32,
        /// Top deformation (controls pointiness)
        rb: f32,
    },

    /// Arc shape (thick ring sector) in XZ plane, extruded along Y
    ArcShape {
        /// Half opening angle in radians
        aperture: f32,
        /// Arc center radius
        radius: f32,
        /// Ring half-thickness
        thickness: f32,
        /// Half the extrusion height along Y
        half_height: f32,
    },

    /// Moon (crescent) shape in XZ plane, extruded along Y
    Moon {
        /// Distance between circle centers
        d: f32,
        /// Outer circle radius
        ra: f32,
        /// Inner (subtracted) circle radius
        rb: f32,
        /// Half the extrusion height along Y
        half_height: f32,
    },

    /// Cross (plus) shape in XZ plane, extruded along Y
    CrossShape {
        /// Half-length of cross arms
        length: f32,
        /// Half-thickness of cross arms
        thickness: f32,
        /// Rounding radius
        round_radius: f32,
        /// Half the extrusion height along Y
        half_height: f32,
    },

    /// Blobby cross (organic) in XZ plane, extruded along Y
    BlobbyCross {
        /// Overall size
        size: f32,
        /// Half the extrusion height along Y
        half_height: f32,
    },

    /// Parabola segment in XY plane, extruded along Z
    ParabolaSegment {
        /// Half-width of the parabola base
        width: f32,
        /// Height of the parabola
        para_height: f32,
        /// Half the extrusion depth along Z
        half_depth: f32,
    },

    /// Regular N-sided polygon prism in XZ plane, extruded along Y
    RegularPolygon {
        /// Circumscribed circle radius (center to vertex)
        radius: f32,
        /// Number of sides (as f32)
        n_sides: f32,
        /// Half the extrusion height along Y
        half_height: f32,
    },

    /// Star polygon prism in XZ plane, extruded along Y
    StarPolygon {
        /// Outer vertex radius
        radius: f32,
        /// Number of star points (as f32)
        n_points: f32,
        /// Inner vertex radius (spike depth)
        m: f32,
        /// Half the extrusion height along Y
        half_height: f32,
    },

    /// Staircase shape in XY plane, extruded along Z
    Stairs {
        /// Width of each step
        step_width: f32,
        /// Height of each step
        step_height: f32,
        /// Number of steps (as f32), at most [`crate::primitives::MAX_STAIR_STEPS`] (read through
        /// `primitives::deserialize_stair_steps`, which refuses a stored count over it)
        #[serde(deserialize_with = "crate::primitives::stairs::deserialize_stair_steps")]
        n_steps: f32,
        /// Half the extrusion depth along Z
        half_depth: f32,
    },

    /// Helix (spiral tube) along Y-axis
    Helix {
        /// Major radius (distance from Y-axis to helix center)
        major_r: f32,
        /// Minor radius (tube thickness)
        minor_r: f32,
        /// Vertical distance per full revolution
        pitch: f32,
        /// Half the height along Y
        half_height: f32,
    },

    /// Regular tetrahedron centered at origin
    Tetrahedron {
        /// Distance from center to face
        size: f32,
    },

    /// Regular dodecahedron centered at origin (GDF)
    Dodecahedron {
        /// Distance from center to face
        radius: f32,
    },

    /// Regular icosahedron centered at origin (GDF)
    Icosahedron {
        /// Distance from center to face
        radius: f32,
    },

    /// Truncated octahedron centered at origin (GDF)
    TruncatedOctahedron {
        /// Distance from center to face
        radius: f32,
    },

    /// Truncated icosahedron (soccer ball) centered at origin (GDF)
    TruncatedIcosahedron {
        /// Distance from center to face
        radius: f32,
    },

    /// Box frame (wireframe box, edges only)
    BoxFrame {
        /// Half-extents along each axis
        half_extents: Vec3,
        /// Edge thickness
        edge: f32,
    },

    /// Diamond surface (Schwarz D TPMS)
    DiamondSurface {
        /// Spatial frequency
        scale: f32,
        /// Shell half-thickness
        thickness: f32,
    },

    /// Neovius surface (TPMS)
    Neovius {
        /// Spatial frequency
        scale: f32,
        /// Shell half-thickness
        thickness: f32,
    },

    /// Lidinoid surface (TPMS)
    Lidinoid {
        /// Spatial frequency
        scale: f32,
        /// Shell half-thickness
        thickness: f32,
    },

    /// IWP surface (TPMS)
    IWP {
        /// Spatial frequency
        scale: f32,
        /// Shell half-thickness
        thickness: f32,
    },

    /// FRD surface (TPMS)
    FRD {
        /// Spatial frequency
        scale: f32,
        /// Shell half-thickness
        thickness: f32,
    },

    /// Fischer-Koch S surface (TPMS)
    FischerKochS {
        /// Spatial frequency
        scale: f32,
        /// Shell half-thickness
        thickness: f32,
    },

    /// PMY surface (TPMS)
    PMY {
        /// Spatial frequency
        scale: f32,
        /// Shell half-thickness
        thickness: f32,
    },

    // === 2D Primitives (extruded to 3D) ===
    /// 2D Circle extruded along Z
    Circle2D {
        /// Circle radius
        radius: f32,
        /// Half-height of extrusion along Z
        half_height: f32,
    },
    /// 2D Rectangle extruded along Z
    Rect2D {
        /// Half-width and half-height of the rectangle
        half_extents: Vec2,
        /// Half-depth of extrusion along Z
        half_height: f32,
    },
    /// 2D Line Segment extruded along Z
    Segment2D {
        /// Start point
        a: Vec2,
        /// End point
        b: Vec2,
        /// Segment thickness (radius)
        thickness: f32,
        /// Half-depth of extrusion along Z
        half_height: f32,
    },
    /// 2D closed polygon extruded along Z. Any simple outline, convex or concave, of 3 vertices or
    /// more: the 2D distance is exact (nearest edge, sign by the even-odd crossing count). A region
    /// with holes is the `XOR` of its outlines (even-odd fill), exact only when the outlines are nested
    /// and do not touch or cross each other. GPU trees take up to
    /// `MAX_GPU_POLYGON_VERTICES` vertices per polygon.
    Polygon2D {
        /// Vertices, in order around the outline (either winding)
        vertices: Vec<Vec2>,
        /// Half-depth of extrusion along Z
        half_height: f32,
    },
    /// 2D Rounded Rectangle extruded along Z
    RoundedRect2D {
        /// Half-extents of the rectangle
        half_extents: Vec2,
        /// Corner rounding radius
        round_radius: f32,
        /// Half-depth of extrusion along Z
        half_height: f32,
    },
    /// 2D Annular (ring) shape extruded along Z
    Annular2D {
        /// Outer radius
        outer_radius: f32,
        /// Ring thickness
        thickness: f32,
        /// Half-depth of extrusion along Z
        half_height: f32,
    },

    // === Operations ===
    /// Union of two shapes (min distance)
    Union {
        /// First operand
        a: Arc<Self>,
        /// Second operand
        b: Arc<Self>,
    },

    /// Intersection of two shapes (max distance)
    Intersection {
        /// First operand
        a: Arc<Self>,
        /// Second operand
        b: Arc<Self>,
    },

    /// Subtraction: a minus b (max of a and -b)
    Subtraction {
        /// Shape to subtract from
        a: Arc<Self>,
        /// Shape to subtract
        b: Arc<Self>,
    },

    /// Smooth union with blending factor k
    SmoothUnion {
        /// First operand
        a: Arc<Self>,
        /// Second operand
        b: Arc<Self>,
        /// Blending radius
        k: f32,
    },

    /// Smooth intersection with blending factor k
    SmoothIntersection {
        /// First operand
        a: Arc<Self>,
        /// Second operand
        b: Arc<Self>,
        /// Blending radius
        k: f32,
    },

    /// Smooth subtraction with blending factor k
    SmoothSubtraction {
        /// Shape to subtract from
        a: Arc<Self>,
        /// Shape to subtract
        b: Arc<Self>,
        /// Blending radius
        k: f32,
    },

    /// Chamfer union: 45-degree beveled blend
    ChamferUnion {
        /// First operand
        a: Arc<Self>,
        /// Second operand
        b: Arc<Self>,
        /// Chamfer radius
        r: f32,
    },

    /// Chamfer intersection: 45-degree beveled blend
    ChamferIntersection {
        /// First operand
        a: Arc<Self>,
        /// Second operand
        b: Arc<Self>,
        /// Chamfer radius
        r: f32,
    },

    /// Chamfer subtraction: 45-degree beveled blend
    ChamferSubtraction {
        /// Shape to subtract from
        a: Arc<Self>,
        /// Shape to subtract
        b: Arc<Self>,
        /// Chamfer radius
        r: f32,
    },

    /// Stairs union: stepped/terraced blend (Mercury hg_sdf)
    StairsUnion {
        /// First operand
        a: Arc<Self>,
        /// Second operand
        b: Arc<Self>,
        /// Blend radius
        r: f32,
        /// Number of steps (n-1 visible steps)
        n: f32,
    },

    /// Stairs intersection: stepped/terraced blend
    StairsIntersection {
        /// First operand
        a: Arc<Self>,
        /// Second operand
        b: Arc<Self>,
        /// Blend radius
        r: f32,
        /// Number of steps
        n: f32,
    },

    /// Stairs subtraction: stepped/terraced blend
    StairsSubtraction {
        /// Shape to subtract from
        a: Arc<Self>,
        /// Shape to subtract
        b: Arc<Self>,
        /// Blend radius
        r: f32,
        /// Number of steps
        n: f32,
    },

    /// XOR (symmetric difference)
    XOR {
        /// Left operand
        a: Arc<Self>,
        /// Right operand
        b: Arc<Self>,
    },

    /// Morph (linear interpolation between two shapes)
    Morph {
        /// Source shape
        a: Arc<Self>,
        /// Target shape
        b: Arc<Self>,
        /// Blend factor (0=a, 1=b)
        t: f32,
    },

    /// Columns union: column-shaped blend
    ColumnsUnion {
        /// Left operand
        a: Arc<Self>,
        /// Right operand
        b: Arc<Self>,
        /// Column radius
        r: f32,
        /// Number of columns
        n: f32,
    },

    /// Columns intersection: column-shaped blend
    ColumnsIntersection {
        /// Left operand
        a: Arc<Self>,
        /// Right operand
        b: Arc<Self>,
        /// Column radius
        r: f32,
        /// Number of columns
        n: f32,
    },

    /// Columns subtraction: column-shaped blend
    ColumnsSubtraction {
        /// Left operand
        a: Arc<Self>,
        /// Right operand
        b: Arc<Self>,
        /// Column radius
        r: f32,
        /// Number of columns
        n: f32,
    },

    /// Pipe: cylindrical surface at intersection
    Pipe {
        /// Left operand
        a: Arc<Self>,
        /// Right operand
        b: Arc<Self>,
        /// Pipe radius
        r: f32,
    },

    /// Engrave: engrave shape b into shape a
    Engrave {
        /// Base shape (receives the engraving)
        a: Arc<Self>,
        /// Engraving shape
        b: Arc<Self>,
        /// Engrave depth
        r: f32,
    },

    /// Groove: cut a groove of shape b into shape a
    Groove {
        /// Base shape (receives the groove)
        a: Arc<Self>,
        /// Groove profile shape
        b: Arc<Self>,
        /// Groove width
        ra: f32,
        /// Groove depth
        rb: f32,
    },

    /// Tongue: add a tongue protrusion
    Tongue {
        /// Base shape
        a: Arc<Self>,
        /// Tongue profile shape
        b: Arc<Self>,
        /// Tongue width
        ra: f32,
        /// Tongue height
        rb: f32,
    },

    /// Exponential smooth union (IQ): exp-weighted smooth min
    ExpSmoothUnion {
        /// Left operand
        a: Arc<Self>,
        /// Right operand
        b: Arc<Self>,
        /// Smoothness parameter
        k: f32,
    },
    /// Exponential smooth intersection
    ExpSmoothIntersection {
        /// Left operand
        a: Arc<Self>,
        /// Right operand
        b: Arc<Self>,
        /// Smoothness parameter
        k: f32,
    },
    /// Exponential smooth subtraction
    ExpSmoothSubtraction {
        /// Left operand
        a: Arc<Self>,
        /// Right operand
        b: Arc<Self>,
        /// Smoothness parameter
        k: f32,
    },

    // === Transforms ===
    /// Translation
    Translate {
        /// Child node
        child: Arc<Self>,
        /// Translation offset
        offset: Vec3,
    },

    /// Rotation (quaternion)
    Rotate {
        /// Child node
        child: Arc<Self>,
        /// Rotation quaternion
        rotation: Quat,
    },

    /// Uniform scale
    Scale {
        /// Child node
        child: Arc<Self>,
        /// Scale factor
        factor: f32,
    },

    /// Non-uniform scale (stretches the shape)
    ScaleNonUniform {
        /// Child node
        child: Arc<Self>,
        /// Scale factors per axis
        factors: Vec3,
    },

    /// Projective (perspective) transform with Lipschitz correction
    ProjectiveTransform {
        /// Child node
        child: Arc<Self>,
        /// Inverse projection matrix (column-major)
        inv_matrix: [f32; 16],
        /// Lipschitz bound for distance correction
        lipschitz_bound: f32,
    },

    /// Free-Form Deformation via control point lattice
    LatticeDeform {
        /// Child node
        child: Arc<Self>,
        /// Control points array
        control_points: Vec<Vec3>,
        /// Number of control points along X
        nx: u32,
        /// Number of control points along Y
        ny: u32,
        /// Number of control points along Z
        nz: u32,
        /// Lattice bounding box minimum
        bbox_min: Vec3,
        /// Lattice bounding box maximum
        bbox_max: Vec3,
    },

    /// SDF Skinning — bone-weight based spatial blending
    SdfSkinning {
        /// Child node
        child: Arc<Self>,
        /// Bone transforms with weights
        bones: Vec<crate::transforms::skinning::BoneTransform>,
    },

    /// Domain warp by a grid of affine maps (trilinear blend, see
    /// [`crate::transforms::GridWarp`]); the child is evaluated at the warped point and the
    /// distance is divided by the warp's computed Lipschitz bound
    GridWarp {
        /// Child node (for example a rest-pose shape posed by an inverse-skinning grid)
        child: Arc<Self>,
        /// The validated grid (read through `transforms::grid_warp::deserialize_warp`, which
        /// recomputes its bounds)
        #[serde(deserialize_with = "crate::transforms::grid_warp::deserialize_warp")]
        warp: Arc<crate::transforms::GridWarp>,
    },

    // === Modifiers ===
    /// Twist around Y-axis (radians per unit height)
    Twist {
        /// Child node
        child: Arc<Self>,
        /// Twist strength (radians per unit)
        strength: f32,
    },

    /// Bend around Y-axis
    Bend {
        /// Child node
        child: Arc<Self>,
        /// Bend curvature
        curvature: f32,
    },

    /// Infinite repetition with spacing
    RepeatInfinite {
        /// Child node
        child: Arc<Self>,
        /// Spacing between repetitions
        spacing: Vec3,
    },

    /// Finite repetition with count and spacing
    RepeatFinite {
        /// Child node
        child: Arc<Self>,
        /// Repeat count per axis: the copies sit at the cell indices
        /// −floor(count/2)..=floor(count/2), so an axis has 2·floor(count/2) + 1 whole copies
        /// (count 0 or 1 gives the child once, 2 or 3 gives 3, 4 or 5 gives 5)
        count: [u32; 3],
        /// Spacing between repetitions
        spacing: Vec3,
    },

    /// Perlin noise displacement
    Noise {
        /// Child node
        child: Arc<Self>,
        /// Noise amplitude
        amplitude: f32,
        /// Noise frequency
        frequency: f32,
        /// Random seed
        seed: u32,
    },

    /// Round edges by subtracting radius
    Round {
        /// Child node
        child: Arc<Self>,
        /// Rounding radius
        radius: f32,
    },

    /// Onion: creates a shell with thickness
    Onion {
        /// Child node
        child: Arc<Self>,
        /// Shell thickness
        thickness: f32,
    },

    /// Elongate along an axis
    Elongate {
        /// Child node
        child: Arc<Self>,
        /// Elongation amount per axis
        amount: Vec3,
    },

    /// Mirror along specified axes (takes absolute value of coordinates)
    Mirror {
        /// Child node
        child: Arc<Self>,
        /// Mirror axes (nonzero = mirrored)
        axes: Vec3,
    },

    /// Revolution around Y-axis (creates rotational symmetry)
    Revolution {
        /// Child node
        child: Arc<Self>,
        /// Radial offset
        offset: f32,
    },

    /// Extrude along Z-axis (creates 3D from XY cross-section)
    Extrude {
        /// Child node
        child: Arc<Self>,
        /// Half the extrusion height
        half_height: f32,
    },

    /// Sweep along a quadratic Bezier curve in the XZ plane.
    /// The child SDF is evaluated at (perpendicular_distance, y, 0).
    /// Creates tubes, channels, or any cross-section shape along a curved path.
    SweepBezier {
        /// Child node (2D cross-section, evaluated in XY)
        child: Arc<Self>,
        /// Bezier start point (XZ plane)
        p0: Vec2,
        /// Bezier control point (XZ plane)
        p1: Vec2,
        /// Bezier end point (XZ plane)
        p2: Vec2,
    },

    /// Taper: the child is evaluated at `(x, y, z) / (1 − y·factor)` (a
    /// perspective map with centre `(0, 1/factor, 0)`), and its distance is
    /// turned into a parent-space bound by `real::taper_bound`.
    Taper {
        /// Child node
        child: Arc<Self>,
        /// Taper factor
        factor: f32,
        /// Reach of the child in its own space, `[r_xz, r_y]` (`|q_xz| ≤ r_xz`,
        /// `|q_y| ≤ r_y`), computed by [`SdfNode::taper`] from the child's
        /// AABB. It bounds the parent-space shape by a cone ∩ slab so that the
        /// singular plane `y = 1/factor` is not reported as a surface.
        /// `[INFINITY; 2]` (unbounded child, or a file written before 2.0)
        /// keeps only the Jacobian bound. Must be recomputed
        /// (`SdfNode::taper`) if the child changes.
        #[serde(default = "taper_reach_unknown")]
        reach: [f32; 2],
    },

    /// Sin-based displacement (post-processing modifier)
    Displacement {
        /// Child node
        child: Arc<Self>,
        /// Displacement strength
        strength: f32,
    },

    /// Sin-based displacement with custom amplitude and per-axis frequency
    /// (= Vec3 frequency for anisotropic patterns、 e.g. elongated diamond scales)
    SineDisplacement {
        /// Child node
        child: Arc<Self>,
        /// Displacement amplitude (= strength magnitude)
        amplitude: f32,
        /// Sin wave frequency per axis (= use `Vec3::splat(f)` for isotropic)
        frequency: glam::Vec3,
    },

    /// Polar repetition around Y-axis
    PolarRepeat {
        /// Child node
        child: Arc<Self>,
        /// Number of copies around Y-axis
        count: u32,
    },

    /// Octant mirror: maps point to first octant with x >= y >= z (48-fold symmetry)
    OctantMirror {
        /// Child node
        child: Arc<Self>,
    },

    /// Shear deformation (modifies evaluation point)
    Shear {
        /// Child node
        child: Arc<Self>,
        /// Shear factors: (xy, xz, yz)
        shear: Vec3,
    },

    /// Animated modifier: applies time-based transformation
    Animated {
        /// Child node
        child: Arc<Self>,
        /// Animation speed multiplier
        speed: f32,
        /// Animation amplitude
        amplitude: f32,
    },

    /// Marks the rigid motion directly below (a translate over a rotate, as `rigid_pose` builds it) as a pose (a part moved into a posed position, as a
    /// rigid fill copy beside a grid warp), not as modelling (a part built in its own frame and
    /// placed into the model)
    ///
    /// Transparent for the distance, the gradient, the bounds and the material: every evaluator
    /// reads its child. Only the rest point ([`crate::eval::eval_rest_point`]) differs: it undoes
    /// that rigid motion and maps back through every other translate / rotate / scale
    Pose {
        /// Child node: the pose's translate and rotate, then the part in the rest pose
        child: Arc<Self>,
    },

    /// Assign a material ID to a subtree (transparent for distance evaluation)
    WithMaterial {
        /// Child node
        child: Arc<Self>,
        /// Material ID (indexes into MaterialLibrary)
        material_id: u32,
    },

    /// Icosahedral symmetry (120-fold) — maps to fundamental domain
    IcosahedralSymmetry {
        /// Child node
        child: Arc<Self>,
    },

    /// Iterated Function System — fractal self-similar folding
    IFS {
        /// Child node
        child: Arc<Self>,
        /// Affine transforms (column-major Mat4)
        transforms: Vec<[f32; 16]>,
        /// Number of iterations
        iterations: u32,
    },

    /// Heightmap displacement — image-based surface perturbation
    HeightmapDisplacement {
        /// Child node
        child: Arc<Self>,
        /// Heightmap data (row-major, grayscale)
        heightmap: Vec<f32>,
        /// Heightmap width
        width: u32,
        /// Heightmap height
        height: u32,
        /// Displacement amplitude
        amplitude: f32,
        /// UV scale
        scale: f32,
    },

    /// Surface roughness — FBM micro-detail noise
    SurfaceRoughness {
        /// Child node
        child: Arc<Self>,
        /// Noise frequency
        frequency: f32,
        /// Noise amplitude
        amplitude: f32,
        /// Number of octaves
        octaves: u32,
    },

    /// Biome terrain — procedural terrain with FBM + Voronoi erosion
    /// Uses radial biome blending (snow, desert, rock, grassland)
    Terrain {
        /// Overall terrain scale (higher = larger terrain features)
        scale: f32,
        /// Vertical amplitude multiplier
        amplitude: f32,
    },

    /// Polar sections swept along a spline axis, each end flat or closed by a dome (see
    /// [`crate::primitives::loft`] for the shape, the field and its bound). Built by
    /// [`SdfNode::loft`] / [`SdfNode::loft_capped`], which check the input and compute `bounds`;
    /// loading recomputes the bounds and refuses stored ones that differ.
    #[serde(deserialize_with = "crate::primitives::loft::deserialize_polar")]
    Loft {
        /// Axis points (a uniform Catmull-Rom curve passes through them)
        axis: Vec<Vec3>,
        /// The direction the section frame's first axis leans toward
        up: Vec3,
        /// Harmonics per section (K)
        harmonics: u32,
        /// Coefficient rows, `2K + 1` each (`a0, a1, b1, …, aK, bK`), row after row
        rows: Vec<f32>,
        /// Dome heights at the start and the end (0 = flat)
        caps: [f32; 2],
        /// The bounds the field is divided by
        bounds: Box<crate::primitives::loft::LoftBounds>,
    },

    /// Curve sections swept along a spline axis: each section a closed counter-clockwise periodic
    /// cubic B-spline of `section_points` control points in the frame's plane, on one periodic knot
    /// vector shared by every row (see
    /// [`crate::primitives::loft`]). Built by [`SdfNode::loft_curves`], which checks the input and
    /// computes `bounds`; loading recomputes the bounds and refuses stored ones that differ.
    #[serde(deserialize_with = "crate::primitives::loft::deserialize_curves")]
    LoftCurves {
        /// Axis points (a uniform Catmull-Rom curve passes through them)
        axis: Vec<Vec3>,
        /// The direction the section frame's first axis leans toward
        up: Vec3,
        /// Control points per section (M)
        section_points: u32,
        /// Control rows, `2M` each (`u0, v0, u1, v1, …`), row after row
        points: Vec<f32>,
        /// The section knots `K0 … KM` shared by every row (periodic, rising)
        knots: Vec<f32>,
        /// Caps at the start and the end: `[H, o_u, o_v]` (height, apex offset in the end frame); H = 0 is flat
        caps: [[f32; 3]; 2],
        /// The bounds the field is divided by
        bounds: Box<crate::primitives::loft::LoftBounds>,
    },

    /// A stack of planar closed-loop sections along local Y, any topology per level (see
    /// [`crate::primitives::SectionStack`]); the field interpolates the levels' 2D distances and is
    /// divided by its Lipschitz bound
    #[serde(deserialize_with = "crate::primitives::section_stack::deserialize_stack")]
    SectionStack(crate::primitives::SectionStack),
    /// A closed 2D polygon extruded along Z: any vertex count, any concavity (a simple polygon); the
    /// exact distance to its edges with the even-odd sign
    /// Closed spline sections stacked along local Y, any number of loops per level, the levels' 2D
    /// distances interpolated C1 along Y (see [`crate::primitives::SmoothSectionStack`]); divided by its
    /// local Lipschitz bound, so 1-Lipschitz
    #[serde(deserialize_with = "crate::primitives::smooth_section_stack::deserialize_stack")]
    SmoothSectionStack(crate::primitives::SmoothSectionStack),
    // Appended last: the positional (bincode) stored forms index variants by position, so a new
    // variant goes at the end and every earlier variant keeps its index
    /// Smooth blend with a choice of kernel (circular / quartic / sigmoid / cubic / quadratic with a soft end) and
    /// boolean (union / intersection / subtraction); law in
    /// [`crate::operations::smooth_blend`]
    SmoothBlend {
        /// Left operand (for subtraction: the shape subtracted from)
        a: Arc<Self>,
        /// Right operand (for subtraction: the shape subtracted)
        b: Arc<Self>,
        /// Blend width (no blend when `k <= 0`)
        k: f32,
        /// The kernel of the smooth minimum
        kernel: crate::operations::SmoothKernel,
        /// The boolean being smoothed
        mode: crate::operations::BlendMode,
    },

    /// Domain warp by Gaussian bells where the shape is pressed (see
    /// [`crate::transforms::BellPull`]); one to one by construction, and the distance is divided by
    /// its slope bound
    BellPull {
        /// Child node
        child: Arc<Self>,
        /// The pulls (read through `transforms::bell_pull::deserialize_pull`, which checks them
        /// again)
        #[serde(deserialize_with = "crate::transforms::bell_pull::deserialize_pull")]
        pull: crate::transforms::BellPull,
    },
    /// Cell repetition with optional mirroring (odd cells reflected, so copies meet
    /// seamlessly); law in [`crate::modifiers::modifier_repeat_cells`]. `neighbours` and
    /// `variation` are present for the stored form; their types hold only the off state until
    /// their law lands.
    /// Appended last (stored indices of earlier variants are fixed).
    RepeatCells {
        /// Child node
        child: Arc<Self>,
        /// Spacing per axis (0 = the axis is not repeated)
        spacing: Vec3,
        /// Cells per axis centred on the origin, or `None` for infinite repetition
        count: Option<[u32; 3]>,
        /// Reflect odd cells
        mirror: bool,
        /// Minimum over the neighbouring cells (not yet supported; read through
        /// `modifiers::repeat_cells::deserialize_neighbours`, which refuses a stored `true`)
        #[serde(deserialize_with = "crate::modifiers::repeat_cells::deserialize_neighbours")]
        neighbours: crate::modifiers::CellNeighbours,
        /// Per-cell variation (not yet supported; read through
        /// `modifiers::repeat_cells::deserialize_variation`, which refuses a stored value)
        #[serde(deserialize_with = "crate::modifiers::repeat_cells::deserialize_variation")]
        variation: Option<crate::modifiers::CellVariation>,
    },

    /// A bar whose radius passes through four values or runs in a straight line, with a bow and a flattening (see
    /// [`crate::primitives::ProfiledBarLaw`]).
    /// Appended last, as the three below (stored indices of earlier variants are fixed).
    #[serde(deserialize_with = "crate::primitives::profiled_bar::deserialize_bar")]
    ProfiledBar(crate::primitives::ProfiledBarLaw),
    /// Smooth union whose width fades with the place, with an optional swell beside the crease (see
    /// [`crate::operations::JoinAround`])
    JoinAround {
        /// First operand
        a: Arc<Self>,
        /// Second operand
        b: Arc<Self>,
        /// The width, its fade and the swell
        #[serde(deserialize_with = "crate::operations::join_around::deserialize_join")]
        join: crate::operations::JoinAround,
    },
    /// A turn about Y that reaches an angle over a length and then stays (see
    /// [`crate::modifiers::TwistStopLaw`])
    TwistStop {
        /// Child node
        child: Arc<Self>,
        /// The angle, where it starts, the length and the easing
        #[serde(deserialize_with = "crate::modifiers::twist_stop::deserialize_stop")]
        stop: crate::modifiers::TwistStopLaw,
    },
    /// A value added where a product of fades says so (see [`crate::operations::AddByPlace`])
    AddByPlace {
        /// Child node
        child: Arc<Self>,
        /// The amount and the fades
        #[serde(deserialize_with = "crate::operations::add_by_place::deserialize_add")]
        add: crate::operations::AddByPlace,
    },
    /// A turn or a nod whose amount comes in between two heights (see
    /// [`crate::modifiers::RotationByHeightLaw`]). Read back with its child, so that a fold is refused then too
    #[serde(deserialize_with = "crate::modifiers::rotation_by_height::deserialize_node")]
    RotationByHeight {
        /// Child node
        child: Arc<Self>,
        /// The axis, its centre, the angle and the two heights
        law: crate::modifiers::RotationByHeightLaw,
    },
    /// A trunk and two branches joined in one operation (see [`crate::operations::BranchJoinLaw`])
    BranchJoin {
        /// The trunk
        trunk: Arc<Self>,
        /// The branch of the first side
        left: Arc<Self>,
        /// The branch of the second side
        right: Arc<Self>,
        /// The two sides and the cleft between them
        #[serde(deserialize_with = "crate::operations::branch_join::deserialize_join")]
        join: Box<crate::operations::BranchJoinLaw>,
    },
    /// Flat sections along a middle line that bends once, closed by a plane at both ends (see
    /// [`crate::primitives::BentSectionStack`])
    #[serde(deserialize_with = "crate::primitives::bent_section_stack::deserialize_stack")]
    BentSectionStack(Box<crate::primitives::BentSectionStack>),
}

impl SdfNode {
    /// Returns the category of this node variant
    pub const fn category(&self) -> SdfCategory {
        match self {
            // === Primitives ===
            Self::Sphere { .. }
            | Self::Box3d { .. }
            | Self::Cylinder { .. }
            | Self::Torus { .. }
            | Self::Plane { .. }
            | Self::Capsule { .. }
            | Self::Cone { .. }
            | Self::Ellipsoid { .. }
            | Self::RoundedCone { .. }
            | Self::Pyramid { .. }
            | Self::Octahedron { .. }
            | Self::HexPrism { .. }
            | Self::Link { .. }
            | Self::Triangle { .. }
            | Self::Bezier { .. }
            | Self::RoundedBox { .. }
            | Self::CappedCone { .. }
            | Self::CappedTorus { .. }
            | Self::RoundedCylinder { .. }
            | Self::TriangularPrism { .. }
            | Self::CutSphere { .. }
            | Self::CutHollowSphere { .. }
            | Self::DeathStar { .. }
            | Self::SolidAngle { .. }
            | Self::Rhombus { .. }
            | Self::Horseshoe { .. }
            | Self::Vesica { .. }
            | Self::InfiniteCylinder { .. }
            | Self::InfiniteCone { .. }
            | Self::Gyroid { .. }
            | Self::MetricBall { .. }
            | Self::Heart { .. }
            | Self::Tube { .. }
            | Self::Barrel { .. }
            | Self::Diamond { .. }
            | Self::ChamferedCube { .. }
            | Self::SchwarzP { .. }
            | Self::Superellipsoid { .. }
            | Self::RoundedX { .. }
            | Self::Pie { .. }
            | Self::Trapezoid { .. }
            | Self::Parallelogram { .. }
            | Self::Tunnel { .. }
            | Self::UnevenCapsule { .. }
            | Self::Egg { .. }
            | Self::ArcShape { .. }
            | Self::Moon { .. }
            | Self::CrossShape { .. }
            | Self::BlobbyCross { .. }
            | Self::ParabolaSegment { .. }
            | Self::RegularPolygon { .. }
            | Self::StarPolygon { .. }
            | Self::Stairs { .. }
            | Self::Helix { .. }
            | Self::Tetrahedron { .. }
            | Self::Dodecahedron { .. }
            | Self::Icosahedron { .. }
            | Self::TruncatedOctahedron { .. }
            | Self::TruncatedIcosahedron { .. }
            | Self::BoxFrame { .. }
            | Self::DiamondSurface { .. }
            | Self::Neovius { .. }
            | Self::Lidinoid { .. }
            | Self::IWP { .. }
            | Self::FRD { .. }
            | Self::FischerKochS { .. }
            | Self::PMY { .. }
            | Self::Circle2D { .. }
            | Self::Rect2D { .. }
            | Self::Segment2D { .. }
            | Self::Polygon2D { .. }
            | Self::Loft { .. }
            | Self::LoftCurves { .. }
            | Self::RoundedRect2D { .. }
            | Self::Annular2D { .. }
            | Self::Terrain { .. }
            | Self::SectionStack(_)
            | Self::SmoothSectionStack(_)
            | Self::ProfiledBar(_)
            | Self::BentSectionStack(_) => SdfCategory::Primitive,

            // === Operations ===
            Self::Union { .. }
            | Self::MetricBlend { .. }
            | Self::Intersection { .. }
            | Self::Subtraction { .. }
            | Self::SmoothUnion { .. }
            | Self::SmoothIntersection { .. }
            | Self::SmoothSubtraction { .. }
            | Self::ChamferUnion { .. }
            | Self::ChamferIntersection { .. }
            | Self::ChamferSubtraction { .. }
            | Self::StairsUnion { .. }
            | Self::StairsIntersection { .. }
            | Self::StairsSubtraction { .. }
            | Self::XOR { .. }
            | Self::Morph { .. }
            | Self::ColumnsUnion { .. }
            | Self::ColumnsIntersection { .. }
            | Self::ColumnsSubtraction { .. }
            | Self::Pipe { .. }
            | Self::Engrave { .. }
            | Self::Groove { .. }
            | Self::Tongue { .. }
            | Self::ExpSmoothUnion { .. }
            | Self::ExpSmoothIntersection { .. }
            | Self::ExpSmoothSubtraction { .. }
            | Self::SmoothBlend { .. }
            | Self::JoinAround { .. }
            | Self::BranchJoin { .. } => SdfCategory::Operation,

            // === Transforms ===
            Self::Translate { .. }
            | Self::Rotate { .. }
            | Self::Scale { .. }
            | Self::ScaleNonUniform { .. }
            | Self::ProjectiveTransform { .. }
            | Self::LatticeDeform { .. }
            | Self::SdfSkinning { .. }
            | Self::GridWarp { .. }
            | Self::BellPull { .. } => SdfCategory::Transform,

            // === Modifiers ===
            Self::Twist { .. }
            | Self::TwistStop { .. }
            | Self::RotationByHeight { .. }
            | Self::AddByPlace { .. }
            | Self::Bend { .. }
            | Self::RepeatInfinite { .. }
            | Self::RepeatFinite { .. }
            | Self::RepeatCells { .. }
            | Self::Noise { .. }
            | Self::Round { .. }
            | Self::Onion { .. }
            | Self::Elongate { .. }
            | Self::Mirror { .. }
            | Self::Revolution { .. }
            | Self::Extrude { .. }
            | Self::SweepBezier { .. }
            | Self::Taper { .. }
            | Self::Displacement { .. }
            | Self::SineDisplacement { .. }
            | Self::PolarRepeat { .. }
            | Self::OctantMirror { .. }
            | Self::Shear { .. }
            | Self::Animated { .. }
            | Self::WithMaterial { .. }
            | Self::Pose { .. }
            | Self::IcosahedralSymmetry { .. }
            | Self::IFS { .. }
            | Self::HeightmapDisplacement { .. }
            | Self::SurfaceRoughness { .. } => SdfCategory::Modifier,
        }
    }

    /// Count total nodes in the tree
    pub fn node_count(&self) -> u32 {
        match self {
            // Primitives: 1 node
            Self::Sphere { .. }
            | Self::Box3d { .. }
            | Self::Cylinder { .. }
            | Self::Torus { .. }
            | Self::Plane { .. }
            | Self::Capsule { .. }
            | Self::Cone { .. }
            | Self::Ellipsoid { .. }
            | Self::RoundedCone { .. }
            | Self::Pyramid { .. }
            | Self::Octahedron { .. }
            | Self::HexPrism { .. }
            | Self::Link { .. }
            | Self::Triangle { .. }
            | Self::Bezier { .. }
            | Self::RoundedBox { .. }
            | Self::CappedCone { .. }
            | Self::CappedTorus { .. }
            | Self::RoundedCylinder { .. }
            | Self::TriangularPrism { .. }
            | Self::CutSphere { .. }
            | Self::CutHollowSphere { .. }
            | Self::DeathStar { .. }
            | Self::SolidAngle { .. }
            | Self::Rhombus { .. }
            | Self::Horseshoe { .. }
            | Self::Vesica { .. }
            | Self::InfiniteCylinder { .. }
            | Self::InfiniteCone { .. }
            | Self::Gyroid { .. }
            | Self::Heart { .. }
            | Self::Tube { .. }
            | Self::Barrel { .. }
            | Self::Diamond { .. }
            | Self::ChamferedCube { .. }
            | Self::SchwarzP { .. }
            | Self::Superellipsoid { .. }
            | Self::RoundedX { .. }
            | Self::Pie { .. }
            | Self::Trapezoid { .. }
            | Self::Parallelogram { .. }
            | Self::Tunnel { .. }
            | Self::UnevenCapsule { .. }
            | Self::Egg { .. }
            | Self::ArcShape { .. }
            | Self::Moon { .. }
            | Self::CrossShape { .. }
            | Self::BlobbyCross { .. }
            | Self::ParabolaSegment { .. }
            | Self::RegularPolygon { .. }
            | Self::StarPolygon { .. }
            | Self::Stairs { .. }
            | Self::Helix { .. }
            | Self::Tetrahedron { .. }
            | Self::Dodecahedron { .. }
            | Self::Icosahedron { .. }
            | Self::TruncatedOctahedron { .. }
            | Self::TruncatedIcosahedron { .. }
            | Self::BoxFrame { .. }
            | Self::DiamondSurface { .. }
            | Self::Neovius { .. }
            | Self::Lidinoid { .. }
            | Self::IWP { .. }
            | Self::FRD { .. }
            | Self::FischerKochS { .. }
            | Self::PMY { .. }
            | Self::Terrain { .. } => 1,

            // Operations: 1 + children
            Self::Union { a, b }
            | Self::Intersection { a, b }
            | Self::Subtraction { a, b }
            | Self::SmoothUnion { a, b, .. }
            | Self::SmoothIntersection { a, b, .. }
            | Self::SmoothSubtraction { a, b, .. }
            | Self::ChamferUnion { a, b, .. }
            | Self::ChamferIntersection { a, b, .. }
            | Self::ChamferSubtraction { a, b, .. }
            | Self::StairsUnion { a, b, .. }
            | Self::StairsIntersection { a, b, .. }
            | Self::StairsSubtraction { a, b, .. }
            | Self::XOR { a, b }
            | Self::Morph { a, b, .. }
            | Self::ColumnsUnion { a, b, .. }
            | Self::ColumnsIntersection { a, b, .. }
            | Self::ColumnsSubtraction { a, b, .. }
            | Self::ExpSmoothUnion { a, b, .. }
            | Self::ExpSmoothIntersection { a, b, .. }
            | Self::ExpSmoothSubtraction { a, b, .. }
            | Self::SmoothBlend { a, b, .. }
            | Self::JoinAround { a, b, .. }
            | Self::Pipe { a, b, .. }
            | Self::Engrave { a, b, .. }
            | Self::Groove { a, b, .. }
            | Self::Tongue { a, b, .. } => 1 + a.node_count() + b.node_count(),
            Self::BranchJoin {
                trunk, left, right, ..
            } => 1 + trunk.node_count() + left.node_count() + right.node_count(),

            // Transforms and modifiers: 1 + child
            Self::Translate { child, .. }
            | Self::Rotate { child, .. }
            | Self::Scale { child, .. }
            | Self::ScaleNonUniform { child, .. }
            | Self::ProjectiveTransform { child, .. }
            | Self::LatticeDeform { child, .. }
            | Self::SdfSkinning { child, .. }
            | Self::GridWarp { child, .. }
            | Self::BellPull { child, .. }
            | Self::Twist { child, .. }
            | Self::TwistStop { child, .. }
            | Self::RotationByHeight { child, .. }
            | Self::AddByPlace { child, .. }
            | Self::Bend { child, .. }
            | Self::RepeatInfinite { child, .. }
            | Self::RepeatFinite { child, .. }
            | Self::RepeatCells { child, .. }
            | Self::Noise { child, .. }
            | Self::Round { child, .. }
            | Self::Onion { child, .. }
            | Self::Elongate { child, .. }
            | Self::Mirror { child, .. }
            | Self::Revolution { child, .. }
            | Self::Extrude { child, .. }
            | Self::SweepBezier { child, .. }
            | Self::Taper { child, .. }
            | Self::Displacement { child, .. }
            | Self::SineDisplacement { child, .. }
            | Self::PolarRepeat { child, .. }
            | Self::OctantMirror { child, .. }
            | Self::Shear { child, .. }
            | Self::Animated { child, .. }
            | Self::WithMaterial { child, .. }
            | Self::Pose { child }
            | Self::IcosahedralSymmetry { child, .. }
            | Self::IFS { child, .. }
            | Self::HeightmapDisplacement { child, .. }
            | Self::SurfaceRoughness { child, .. } => 1 + child.node_count(),

            Self::MetricBlend { inner, outer, .. } => 1 + inner.node_count() + outer.node_count(),

            #[allow(unreachable_patterns)]
            _ => 1,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sphere_creation() {
        let sphere = SdfNode::sphere(1.0);
        assert_eq!(sphere.node_count(), 1);
    }

    #[test]
    fn test_union() {
        let a = SdfNode::sphere(1.0);
        let b = SdfNode::box3d(2.0, 2.0, 2.0);
        let union = a.union(b);
        assert_eq!(union.node_count(), 3);
    }

    #[test]
    fn test_transform_chain() {
        let shape = SdfNode::sphere(1.0)
            .translate(1.0, 0.0, 0.0)
            .rotate_euler(0.0, std::f32::consts::PI, 0.0)
            .scale(2.0);
        assert_eq!(shape.node_count(), 4);
    }

    #[test]
    fn test_category_primitive() {
        assert_eq!(SdfNode::sphere(1.0).category(), SdfCategory::Primitive);
        assert_eq!(
            SdfNode::box3d(1.0, 1.0, 1.0).category(),
            SdfCategory::Primitive
        );
        assert_eq!(
            SdfNode::cylinder(0.5, 1.0).category(),
            SdfCategory::Primitive
        );
        assert_eq!(SdfNode::torus(1.0, 0.3).category(), SdfCategory::Primitive);
    }

    #[test]
    fn test_category_operation() {
        let u = SdfNode::sphere(1.0).union(SdfNode::box3d(1.0, 1.0, 1.0));
        assert_eq!(u.category(), SdfCategory::Operation);
        let s = SdfNode::sphere(1.0).smooth_union(SdfNode::box3d(1.0, 1.0, 1.0), 0.2);
        assert_eq!(s.category(), SdfCategory::Operation);
    }

    #[test]
    fn test_category_transform() {
        let t = SdfNode::sphere(1.0).translate(1.0, 0.0, 0.0);
        assert_eq!(t.category(), SdfCategory::Transform);
        let r = SdfNode::sphere(1.0).rotate_euler(0.0, 1.0, 0.0);
        assert_eq!(r.category(), SdfCategory::Transform);
        let s = SdfNode::sphere(1.0).scale(2.0);
        assert_eq!(s.category(), SdfCategory::Transform);
    }

    #[test]
    fn test_category_modifier() {
        let t = SdfNode::sphere(1.0).twist(0.5);
        assert_eq!(t.category(), SdfCategory::Modifier);
        let b = SdfNode::sphere(1.0).bend(0.3);
        assert_eq!(b.category(), SdfCategory::Modifier);
    }

    #[test]
    fn test_category_total() {
        assert_eq!(SdfCategory::total(), 146);
    }

    #[test]
    fn test_node_count_leaf() {
        assert_eq!(SdfNode::sphere(1.0).node_count(), 1);
        assert_eq!(SdfNode::box3d(1.0, 1.0, 1.0).node_count(), 1);
        assert_eq!(SdfNode::torus(1.0, 0.3).node_count(), 1);
    }

    #[test]
    fn test_node_count_deep_tree() {
        let tree = SdfNode::sphere(1.0)
            .union(SdfNode::box3d(1.0, 1.0, 1.0))
            .translate(1.0, 0.0, 0.0)
            .scale(2.0)
            .twist(0.5);
        assert_eq!(tree.node_count(), 6); // sphere + box + union + translate + scale + twist
    }

    #[test]
    fn test_clone_equivalence() {
        let a = SdfNode::sphere(1.0).smooth_union(SdfNode::box3d(1.0, 1.0, 1.0), 0.2);
        let b = a.clone();
        assert_eq!(format!("{:?}", a), format!("{:?}", b));
    }

    #[test]
    fn test_sdf_tree_creation() {
        let node = SdfNode::sphere(1.0).union(SdfNode::box3d(1.0, 1.0, 1.0));
        let tree = SdfTree::new(node);
        assert!(tree.node_count() >= 3);
    }

    #[test]
    fn test_node_count_operations() {
        let xor = SdfNode::sphere(1.0).xor(SdfNode::box3d(1.0, 1.0, 1.0));
        assert_eq!(xor.node_count(), 3);
        let morph = SdfNode::sphere(1.0).morph(SdfNode::box3d(1.0, 1.0, 1.0), 0.5);
        assert_eq!(morph.node_count(), 3);
    }
}
