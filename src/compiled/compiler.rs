//! Compiler: SdfNode tree → CompiledSdf bytecode
//!
//! Converts the recursive Arc-based tree structure into a flat
//! instruction array for cache-efficient evaluation.
//!
//! Author: Moroya Sakamoto

use super::instruction::Instruction;
use crate::types::SdfNode;
use crate::work_stack::WorkStack;

/// Error type for SDF compilation failures.
#[derive(Debug, thiserror::Error)]
pub enum CompileError {
    /// A primitive in the SDF tree is not supported by the bytecode compiler.
    #[error(
        "Unsupported primitive for bytecode compilation: {0}. Use eval() or transpiler instead."
    )]
    UnsupportedPrimitive(String),

    /// The SDF tree is too deep and would overflow the evaluation stack.
    #[error("SDF tree requires stack depth {required} but maximum is {limit} ({kind} stack)")]
    StackOverflow {
        /// Kind of stack that overflows ("value" or "coordinate")
        kind: &'static str,
        /// Required depth
        required: usize,
        /// Maximum allowed depth
        limit: usize,
    },
}

/// Compiled SDF representation
///
/// A flat array of instructions that can be evaluated without
/// recursion or pointer chasing. Construct it with [`CompiledSdf::compile`]
/// / [`CompiledSdf::try_compile`]; the bytecode is read through
/// [`instructions`](Self::instructions) / [`aux_data`](Self::aux_data) and
/// the compile-time facts through [`node_count`](Self::node_count) /
/// [`lipschitz`](Self::lipschitz) (fields are private since 2.0, so new
/// compile-time data can be added without a major bump).
#[derive(Clone, Debug)]
pub struct CompiledSdf {
    /// The instruction bytecode
    pub(crate) instructions: Vec<Instruction>,
    /// Auxiliary data buffer for operations whose data exceeds `Instruction::params`.
    /// Indexed by `Instruction::aux_offset` / `Instruction::aux_len`.
    pub(crate) aux_data: Vec<f32>,
    /// Original node count (for statistics)
    pub(crate) node_count: usize,
    /// Lipschitz bound of the field on its exterior, see [`Self::lipschitz`].
    pub(crate) lipschitz: f32,
}

impl CompiledSdf {
    /// The instruction bytecode (postfix, with `PopTransform` frames).
    #[inline]
    #[must_use]
    pub fn instructions(&self) -> &[Instruction] {
        &self.instructions
    }

    /// Auxiliary data for operations whose data exceeds `Instruction::params`
    /// (heightmaps, lattices, bones, polygon vertices), indexed by
    /// `Instruction::aux_offset` / `aux_len`.
    #[inline]
    #[must_use]
    pub fn aux_data(&self) -> &[f32] {
        &self.aux_data
    }

    /// Number of `SdfNode`s the bytecode was compiled from.
    #[inline]
    #[must_use]
    pub const fn node_count(&self) -> usize {
        self.node_count
    }

    /// Lipschitz bound of the field on its exterior
    /// ([`crate::interval::eval_lipschitz`] at compile time). The marchers
    /// step by `d / lipschitz`, so a compiled TPMS (√3 … 7) traces correctly
    /// with the default config; `f32::INFINITY` when the tree has no finite
    /// bound (domain repetition, taper, …), in which case they step by `d`.
    #[inline]
    #[must_use]
    pub const fn lipschitz(&self) -> f32 {
        self.lipschitz
    }

    /// Compile an SdfNode tree into bytecode.
    ///
    /// # Panics
    ///
    /// Panics if the tree contains unsupported primitives (Triangle, Bezier).
    /// Use [`try_compile`](Self::try_compile) for a non-panicking alternative.
    pub fn compile(node: &SdfNode) -> Self {
        Self::try_compile(node)
            .expect("CompiledSdf::compile() failed: unsupported primitive in SDF tree")
    }

    /// Compile an SdfNode tree into bytecode, returning an error on failure.
    ///
    /// Use this instead of [`compile`](Self::compile) when the SDF tree may contain
    /// primitives that cannot be represented in bytecode (e.g. Triangle, Bezier which
    /// exceed the params\[6\] limit) or when the tree may be too deep for the
    /// fixed-size evaluation stacks (value: 64, coordinate: 32).
    pub fn try_compile(node: &SdfNode) -> Result<Self, CompileError> {
        validate_for_compile(node)?;

        let (value_depth, coord_depth) = compute_stack_depths(node);
        if value_depth > MAX_VALUE_STACK {
            return Err(CompileError::StackOverflow {
                kind: "value",
                required: value_depth,
                limit: MAX_VALUE_STACK,
            });
        }
        if coord_depth > MAX_COORD_STACK {
            return Err(CompileError::StackOverflow {
                kind: "coordinate",
                required: coord_depth,
                limit: MAX_COORD_STACK,
            });
        }

        let mut compiler = Compiler::new();
        compiler.compile_node(node);
        if let Some(e) = compiler.refused.take() {
            return Err(e);
        }
        compiler.instructions.push(Instruction::end());

        Ok(Self {
            instructions: compiler.instructions,
            aux_data: compiler.aux_data,
            node_count: compiler.node_count,
            lipschitz: crate::interval::eval_lipschitz(node),
        })
    }

    /// Get the number of instructions
    #[inline]
    pub const fn instruction_count(&self) -> usize {
        self.instructions.len()
    }

    /// Get memory usage in bytes
    #[inline]
    pub const fn memory_size(&self) -> usize {
        self.instructions.len() * std::mem::size_of::<Instruction>()
            + self.aux_data.len() * std::mem::size_of::<f32>()
    }
}

/// Internal compiler state
struct Compiler {
    instructions: Vec<Instruction>,
    aux_data: Vec<f32>,
    node_count: usize,
    /// The first node the bytecode has no law for (validate_for_compile refuses the same nodes
    /// before compiling; this keeps the compiler itself total: it records the refusal and emits
    /// nothing for that node, and try_compile returns the error)
    refused: Option<CompileError>,
}

/// How the compiler continues below a node (see `Compiler::open`)
enum Step<'a> {
    /// No children
    Leaf,
    /// One child that adds no instruction of its own (material, animation, pose)
    Pass(&'a SdfNode),
    /// Two operands, then the node's operation
    Binary {
        a: &'a SdfNode,
        b: &'a SdfNode,
        op: BinOp,
    },
    /// One child inside the coordinate frame opened by the instruction at `inst_idx`
    Wrap { child: &'a SdfNode, inst_idx: usize },
}

/// The operation of a binary node: `open` reads it in the node's own arm, with that arm's fields,
/// so emitting it after the two operands matches every operation there is and no other node
#[derive(Clone, Copy)]
enum BinOp {
    MetricBlend {
        center: glam::Vec3,
        radius: f32,
        skin: f32,
    },
    Union,
    Intersection,
    Subtraction,
    SmoothUnion {
        k: f32,
    },
    SmoothIntersection {
        k: f32,
    },
    SmoothSubtraction {
        k: f32,
    },
    ChamferUnion {
        r: f32,
    },
    ChamferIntersection {
        r: f32,
    },
    ChamferSubtraction {
        r: f32,
    },
    StairsUnion {
        r: f32,
        n: f32,
    },
    StairsIntersection {
        r: f32,
        n: f32,
    },
    StairsSubtraction {
        r: f32,
        n: f32,
    },
    Xor,
    Morph {
        t: f32,
    },
    ColumnsUnion {
        r: f32,
        n: f32,
    },
    ColumnsIntersection {
        r: f32,
        n: f32,
    },
    ColumnsSubtraction {
        r: f32,
        n: f32,
    },
    Pipe {
        r: f32,
    },
    Engrave {
        r: f32,
    },
    Groove {
        ra: f32,
        rb: f32,
    },
    Tongue {
        ra: f32,
        rb: f32,
    },
    ExpSmoothUnion {
        k: f32,
    },
    ExpSmoothIntersection {
        k: f32,
    },
    ExpSmoothSubtraction {
        k: f32,
    },
    SmoothBlend {
        k: f32,
        kernel: crate::operations::SmoothKernel,
        mode: crate::operations::BlendMode,
    },
}

impl BinOp {
    /// The instruction this operation emits after its two operands (built when it is emitted,
    /// so it is constructed once, in place)
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn instruction(self) -> Instruction {
        match self {
            Self::MetricBlend {
                center,
                radius,
                skin,
            } => Instruction::metric_blend(center.x, center.y, center.z, radius, skin),
            Self::Union => Instruction::union(),
            Self::Intersection => Instruction::intersection(),
            Self::Subtraction => Instruction::subtraction(),
            Self::SmoothUnion { k } => Instruction::smooth_union(k),
            Self::SmoothIntersection { k } => Instruction::smooth_intersection(k),
            Self::SmoothSubtraction { k } => Instruction::smooth_subtraction(k),
            Self::ChamferUnion { r } => Instruction::chamfer_union(r),
            Self::ChamferIntersection { r } => Instruction::chamfer_intersection(r),
            Self::ChamferSubtraction { r } => Instruction::chamfer_subtraction(r),
            Self::StairsUnion { r, n } => Instruction::stairs_union(r, n),
            Self::StairsIntersection { r, n } => Instruction::stairs_intersection(r, n),
            Self::StairsSubtraction { r, n } => Instruction::stairs_subtraction(r, n),
            Self::Xor => Instruction::xor(),
            Self::Morph { t } => Instruction::morph(t),
            Self::ColumnsUnion { r, n } => Instruction::columns_union(r, n),
            Self::ColumnsIntersection { r, n } => Instruction::columns_intersection(r, n),
            Self::ColumnsSubtraction { r, n } => Instruction::columns_subtraction(r, n),
            Self::Pipe { r } => Instruction::pipe(r),
            Self::Engrave { r } => Instruction::engrave(r),
            Self::Groove { ra, rb } => Instruction::groove(ra, rb),
            Self::Tongue { ra, rb } => Instruction::tongue(ra, rb),
            Self::ExpSmoothUnion { k } => Instruction::exp_smooth_union(k),
            Self::ExpSmoothIntersection { k } => Instruction::exp_smooth_intersection(k),
            Self::ExpSmoothSubtraction { k } => Instruction::exp_smooth_subtraction(k),
            Self::SmoothBlend { k, kernel, mode } => Instruction::smooth_blend(k, kernel, mode),
        }
    }
}

/// The compiler's output for `node` with `native_levels` levels of native recursion (0: the loop
/// alone; `u32::MAX`: recursion alone): instructions, aux data, node count and the refusal, for
/// the test that compares the two drivers bitwise
#[cfg(test)]
pub fn compile_with_native_levels(
    node: &SdfNode,
    native_levels: u32,
) -> (Vec<Instruction>, Vec<f32>, usize, Option<CompileError>) {
    let mut c = Compiler::new();
    c.compile_rec(node, 0, native_levels);
    (c.instructions, c.aux_data, c.node_count, c.refused)
}

/// Levels `Compiler::compile_rec` recurses natively before it hands a subtree to the loop (largest
/// frame 463 B, x86-64 debug; 128 keeps one walk within 64 KiB with a tenth to spare)
pub const COMPILE_NATIVE_LEVELS: u32 = 128;

/// What `Compiler::compile_node` still has to do, innermost last
enum Owed<'a> {
    /// compile this binary node's second operand and its subtree, then its operation
    Second(BinOp, &'a SdfNode),
    /// emit this binary node's operation (both operands are compiled)
    Op(BinOp),
    /// close the transform or modifier opened at this instruction
    Close(usize),
}

impl Compiler {
    fn new() -> Self {
        Self {
            instructions: Vec::with_capacity(256),
            aux_data: Vec::new(),
            node_count: 0,
            refused: None,
        }
    }

    /// Record that the bytecode cannot represent `name` (the first refusal is kept)
    fn refuse(&mut self, name: &str) {
        if self.refused.is_none() {
            self.refused = Some(CompileError::UnsupportedPrimitive(name.to_owned()));
        }
    }

    /// Append floats to the auxiliary data buffer, returning (offset, len).
    fn push_aux(&mut self, data: &[f32]) -> (u32, u32) {
        let offset = self.aux_data.len() as u32;
        self.aux_data.extend_from_slice(data);
        (offset, data.len() as u32)
    }

    /// Compile a node and its subtree
    ///
    /// Walks the tree without recursing: `open` emits what a node puts before its children and
    /// says how its children are compiled; what is owed after a child (the operation after two
    /// operands, the pop after a transform's child) waits on a work stack, so the depth of a tree
    /// is bounded by the heap, not by the stack of the thread or of a wasm module
    /// (`tests/test_compile_stack_budget.rs`).
    fn compile_node(&mut self, root: &SdfNode) {
        self.compile_rec(root, 0, COMPILE_NATIVE_LEVELS);
    }

    /// Compile `node` at `depth` levels below the root: native recursion for the first
    /// `native_levels` levels, the work-stack loop below that (both through `open`,
    /// [`BinOp::instruction`] and `close_wrap`; `native_levels` is `COMPILE_NATIVE_LEVELS` except
    /// in the test that runs both drivers alone)
    pub(crate) fn compile_rec(&mut self, node: &SdfNode, depth: u32, native_levels: u32) {
        if depth >= native_levels {
            self.compile_iter(node);
            return;
        }
        match self.open(node) {
            Step::Leaf => {}
            Step::Pass(child) => self.compile_rec(child, depth + 1, native_levels),
            Step::Binary { a, b, op } => {
                // post-order: left, right, op
                self.compile_rec(a, depth + 1, native_levels);
                self.compile_rec(b, depth + 1, native_levels);
                self.instructions.push(op.instruction());
            }
            Step::Wrap { child, inst_idx } => {
                self.compile_rec(child, depth + 1, native_levels);
                self.close_wrap(inst_idx);
            }
        }
    }

    /// Compile `root` and its subtree without recursing
    // out of line: it runs only past the native levels, and the gate checks by name that it
    // does not call itself
    #[inline(never)]
    fn compile_iter(&mut self, root: &SdfNode) {
        let mut pending: WorkStack<Owed<'_>, 128> = WorkStack::new();
        let mut node = root;
        loop {
            // down the first children to a leaf (open emits what each node puts first)
            loop {
                match self.open(node) {
                    Step::Leaf => break,
                    Step::Pass(child) => node = child,
                    Step::Binary { a, b, op } => {
                        // post-order: left, right, op (the op is owed once the right side is
                        // under way, so each level holds one entry)
                        pending.push(Owed::Second(op, b));
                        node = a;
                    }
                    Step::Wrap { child, inst_idx } => {
                        pending.push(Owed::Close(inst_idx));
                        node = child;
                    }
                }
            }
            // back up, emitting what is owed, until a second operand is next or the root is done
            loop {
                match pending.pop() {
                    None => return,
                    Some(Owed::Second(op, b)) => {
                        pending.push(Owed::Op(op));
                        node = b;
                        break;
                    }
                    Some(Owed::Op(op)) => self.instructions.push(op.instruction()),
                    Some(Owed::Close(inst_idx)) => self.close_wrap(inst_idx),
                }
            }
        }
    }

    /// Close a transform or modifier: pop its coordinate frame and point its skip offset past
    /// the pop
    #[inline]
    fn close_wrap(&mut self, inst_idx: usize) {
        self.instructions.push(Instruction::pop_transform());
        self.instructions[inst_idx].skip_offset = self.instructions.len() as u32;
    }

    /// Emit what a node puts before its children and say how its children are compiled
    ///
    /// A leaf emits its instruction (or records a refusal); a transform or modifier emits its
    /// opening instruction; a binary operation emits nothing yet and hands back the instruction
    /// that follows its two operands.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn open<'a>(&mut self, node: &'a SdfNode) -> Step<'a> {
        self.node_count += 1;
        let mut step = Step::Leaf;

        match node {
            // === Primitives ===
            SdfNode::Sphere { radius } => {
                self.instructions.push(Instruction::sphere(*radius));
            }

            SdfNode::Box3d { half_extents } => {
                self.instructions.push(Instruction::box3d(
                    half_extents.x,
                    half_extents.y,
                    half_extents.z,
                ));
            }

            SdfNode::Cylinder {
                radius,
                half_height,
            } => {
                self.instructions
                    .push(Instruction::cylinder(*radius, *half_height));
            }

            SdfNode::Torus {
                major_radius,
                minor_radius,
            } => {
                self.instructions
                    .push(Instruction::torus(*major_radius, *minor_radius));
            }

            SdfNode::Plane { normal, distance } => {
                self.instructions
                    .push(Instruction::plane(normal.x, normal.y, normal.z, *distance));
            }

            SdfNode::Capsule {
                point_a,
                point_b,
                radius,
            } => {
                self.instructions.push(Instruction::capsule(
                    point_a.x, point_a.y, point_a.z, point_b.x, point_b.y, point_b.z, *radius,
                ));
            }

            SdfNode::Cone {
                radius,
                half_height,
            } => {
                self.instructions
                    .push(Instruction::cone(*radius, *half_height));
            }

            SdfNode::Ellipsoid { radii } => {
                self.instructions
                    .push(Instruction::ellipsoid(radii.x, radii.y, radii.z));
            }

            SdfNode::RoundedCone {
                r1,
                r2,
                half_height,
            } => {
                self.instructions
                    .push(Instruction::rounded_cone(*r1, *r2, *half_height));
            }

            SdfNode::Pyramid { half_height } => {
                self.instructions.push(Instruction::pyramid(*half_height));
            }

            SdfNode::Octahedron { size } => {
                self.instructions.push(Instruction::octahedron(*size));
            }

            SdfNode::HexPrism {
                hex_radius,
                half_height,
            } => {
                self.instructions
                    .push(Instruction::hex_prism(*hex_radius, *half_height));
            }

            SdfNode::Link {
                half_length,
                r1,
                r2,
            } => {
                self.instructions
                    .push(Instruction::link(*half_length, *r1, *r2));
            }

            SdfNode::Triangle { .. } => self.refuse("Triangle"),

            SdfNode::SectionStack(_) => self.refuse("SectionStack"),
            SdfNode::SmoothSectionStack(_) => self.refuse("SmoothSectionStack"),

            SdfNode::Bezier { .. } => self.refuse("Bezier"),

            // === Extended Primitives (38 new) ===
            SdfNode::RoundedBox {
                half_extents,
                round_radius,
            } => {
                self.instructions.push(Instruction::rounded_box(
                    half_extents.x,
                    half_extents.y,
                    half_extents.z,
                    *round_radius,
                ));
            }

            SdfNode::CappedCone {
                half_height,
                r1,
                r2,
            } => {
                self.instructions
                    .push(Instruction::capped_cone(*half_height, *r1, *r2));
            }

            SdfNode::CappedTorus {
                major_radius,
                minor_radius,
                cap_angle,
            } => {
                self.instructions.push(Instruction::capped_torus(
                    *major_radius,
                    *minor_radius,
                    *cap_angle,
                ));
            }

            SdfNode::RoundedCylinder {
                radius,
                round_radius,
                half_height,
            } => {
                self.instructions.push(Instruction::rounded_cylinder(
                    *radius,
                    *round_radius,
                    *half_height,
                ));
            }

            SdfNode::TriangularPrism { width, half_depth } => {
                self.instructions
                    .push(Instruction::triangular_prism(*width, *half_depth));
            }

            SdfNode::CutSphere { radius, cut_height } => {
                self.instructions
                    .push(Instruction::cut_sphere(*radius, *cut_height));
            }

            SdfNode::CutHollowSphere {
                radius,
                cut_height,
                thickness,
            } => {
                self.instructions.push(Instruction::cut_hollow_sphere(
                    *radius,
                    *cut_height,
                    *thickness,
                ));
            }

            SdfNode::DeathStar { ra, rb, d } => {
                self.instructions
                    .push(Instruction::death_star(*ra, *rb, *d));
            }

            SdfNode::SolidAngle { angle, radius } => {
                self.instructions
                    .push(Instruction::solid_angle(*angle, *radius));
            }

            SdfNode::Rhombus {
                la,
                lb,
                half_height,
                round_radius,
            } => {
                self.instructions
                    .push(Instruction::rhombus(*la, *lb, *half_height, *round_radius));
            }

            SdfNode::Horseshoe {
                angle,
                radius,
                half_length,
                width,
                thickness,
            } => {
                self.instructions.push(Instruction::horseshoe(
                    *angle,
                    *radius,
                    *half_length,
                    *width,
                    *thickness,
                ));
            }

            SdfNode::Vesica { radius, half_dist } => {
                self.instructions
                    .push(Instruction::vesica(*radius, *half_dist));
            }

            SdfNode::InfiniteCylinder { radius } => {
                self.instructions
                    .push(Instruction::infinite_cylinder(*radius));
            }

            SdfNode::InfiniteCone { angle } => {
                self.instructions.push(Instruction::infinite_cone(*angle));
            }

            SdfNode::Gyroid { scale, thickness } => {
                self.instructions
                    .push(Instruction::gyroid(*scale, *thickness));
            }

            SdfNode::MetricBall {
                radius,
                w_l1,
                w_l2,
                w_linf,
            } => {
                self.instructions
                    .push(Instruction::metric_ball(*radius, *w_l1, *w_l2, *w_linf));
            }

            SdfNode::MetricBlend {
                inner,
                outer,
                center,
                radius,
                skin,
            } => {
                // stack order matches the binary ops: inner first, outer second
                step = Step::Binary {
                    a: inner,
                    b: outer,
                    op: BinOp::MetricBlend {
                        center: *center,
                        radius: *radius,
                        skin: *skin,
                    },
                };
            }

            SdfNode::Heart { size } => {
                self.instructions.push(Instruction::heart(*size));
            }

            SdfNode::Tube {
                outer_radius,
                thickness,
                half_height,
            } => {
                self.instructions
                    .push(Instruction::tube(*outer_radius, *thickness, *half_height));
            }

            SdfNode::Barrel {
                radius,
                half_height,
                bulge,
            } => {
                self.instructions
                    .push(Instruction::barrel(*radius, *half_height, *bulge));
            }

            SdfNode::Diamond {
                radius,
                half_height,
            } => {
                self.instructions
                    .push(Instruction::diamond(*radius, *half_height));
            }

            SdfNode::ChamferedCube {
                half_extents,
                chamfer,
            } => {
                self.instructions.push(Instruction::chamfered_cube(
                    half_extents.x,
                    half_extents.y,
                    half_extents.z,
                    *chamfer,
                ));
            }

            SdfNode::SchwarzP { scale, thickness } => {
                self.instructions
                    .push(Instruction::schwarz_p(*scale, *thickness));
            }

            SdfNode::Superellipsoid {
                half_extents,
                e1,
                e2,
            } => {
                self.instructions.push(Instruction::superellipsoid(
                    half_extents.x,
                    half_extents.y,
                    half_extents.z,
                    *e1,
                    *e2,
                ));
            }

            SdfNode::RoundedX {
                width,
                round_radius,
                half_height,
            } => {
                self.instructions
                    .push(Instruction::rounded_x(*width, *round_radius, *half_height));
            }

            SdfNode::Pie {
                angle,
                radius,
                half_height,
            } => {
                self.instructions
                    .push(Instruction::pie(*angle, *radius, *half_height));
            }

            SdfNode::Trapezoid {
                r1,
                r2,
                trap_height,
                half_depth,
            } => {
                self.instructions
                    .push(Instruction::trapezoid(*r1, *r2, *trap_height, *half_depth));
            }

            SdfNode::Parallelogram {
                width,
                para_height,
                skew,
                half_depth,
            } => {
                self.instructions.push(Instruction::parallelogram(
                    *width,
                    *para_height,
                    *skew,
                    *half_depth,
                ));
            }

            SdfNode::Tunnel {
                width,
                height_2d,
                half_depth,
            } => {
                self.instructions
                    .push(Instruction::tunnel(*width, *height_2d, *half_depth));
            }

            SdfNode::UnevenCapsule {
                r1,
                r2,
                cap_height,
                half_depth,
            } => {
                self.instructions.push(Instruction::uneven_capsule(
                    *r1,
                    *r2,
                    *cap_height,
                    *half_depth,
                ));
            }

            SdfNode::Egg { ra, rb } => {
                self.instructions.push(Instruction::egg(*ra, *rb));
            }

            SdfNode::ArcShape {
                aperture,
                radius,
                thickness,
                half_height,
            } => {
                self.instructions.push(Instruction::arc_shape(
                    *aperture,
                    *radius,
                    *thickness,
                    *half_height,
                ));
            }

            SdfNode::Moon {
                d,
                ra,
                rb,
                half_height,
            } => {
                self.instructions
                    .push(Instruction::moon(*d, *ra, *rb, *half_height));
            }

            SdfNode::CrossShape {
                length,
                thickness,
                round_radius,
                half_height,
            } => {
                self.instructions.push(Instruction::cross_shape(
                    *length,
                    *thickness,
                    *round_radius,
                    *half_height,
                ));
            }

            SdfNode::BlobbyCross { size, half_height } => {
                self.instructions
                    .push(Instruction::blobby_cross(*size, *half_height));
            }

            SdfNode::ParabolaSegment {
                width,
                para_height,
                half_depth,
            } => {
                self.instructions.push(Instruction::parabola_segment(
                    *width,
                    *para_height,
                    *half_depth,
                ));
            }

            SdfNode::RegularPolygon {
                radius,
                n_sides,
                half_height,
            } => {
                self.instructions.push(Instruction::regular_polygon(
                    *radius,
                    *n_sides,
                    *half_height,
                ));
            }

            SdfNode::StarPolygon {
                radius,
                n_points,
                m,
                half_height,
            } => {
                self.instructions.push(Instruction::star_polygon(
                    *radius,
                    *n_points,
                    *m,
                    *half_height,
                ));
            }

            SdfNode::Stairs {
                step_width,
                step_height,
                n_steps,
                half_depth,
            } => {
                self.instructions.push(Instruction::stairs(
                    *step_width,
                    *step_height,
                    *n_steps,
                    *half_depth,
                ));
            }

            SdfNode::Helix {
                major_r,
                minor_r,
                pitch,
                half_height,
            } => {
                self.instructions.push(Instruction::helix(
                    *major_r,
                    *minor_r,
                    *pitch,
                    *half_height,
                ));
            }

            SdfNode::Tetrahedron { size } => {
                self.instructions.push(Instruction::tetrahedron(*size));
            }

            SdfNode::Dodecahedron { radius } => {
                self.instructions.push(Instruction::dodecahedron(*radius));
            }

            SdfNode::Icosahedron { radius } => {
                self.instructions.push(Instruction::icosahedron(*radius));
            }

            SdfNode::TruncatedOctahedron { radius } => {
                self.instructions
                    .push(Instruction::truncated_octahedron(*radius));
            }

            SdfNode::TruncatedIcosahedron { radius } => {
                self.instructions
                    .push(Instruction::truncated_icosahedron(*radius));
            }

            SdfNode::BoxFrame { half_extents, edge } => {
                self.instructions
                    .push(Instruction::box_frame(*half_extents, *edge));
            }

            SdfNode::DiamondSurface { scale, thickness } => {
                self.instructions
                    .push(Instruction::diamond_surface(*scale, *thickness));
            }

            SdfNode::Neovius { scale, thickness } => {
                self.instructions
                    .push(Instruction::neovius(*scale, *thickness));
            }

            SdfNode::Lidinoid { scale, thickness } => {
                self.instructions
                    .push(Instruction::lidinoid(*scale, *thickness));
            }

            SdfNode::IWP { scale, thickness } => {
                self.instructions.push(Instruction::iwp(*scale, *thickness));
            }

            SdfNode::FRD { scale, thickness } => {
                self.instructions.push(Instruction::frd(*scale, *thickness));
            }

            SdfNode::FischerKochS { scale, thickness } => {
                self.instructions
                    .push(Instruction::fischer_koch_s(*scale, *thickness));
            }

            SdfNode::PMY { scale, thickness } => {
                self.instructions.push(Instruction::pmy(*scale, *thickness));
            }

            // === Binary Operations ===
            // For binary operations, we use post-order: left, right, op
            SdfNode::Union { a, b, .. } => {
                step = Step::Binary {
                    a,
                    b,
                    op: BinOp::Union,
                };
            }

            SdfNode::Intersection { a, b, .. } => {
                step = Step::Binary {
                    a,
                    b,
                    op: BinOp::Intersection,
                };
            }

            SdfNode::Subtraction { a, b, .. } => {
                step = Step::Binary {
                    a,
                    b,
                    op: BinOp::Subtraction,
                };
            }

            SdfNode::SmoothUnion { a, b, k, .. } => {
                step = Step::Binary {
                    a,
                    b,
                    op: BinOp::SmoothUnion { k: *k },
                };
            }

            SdfNode::SmoothIntersection { a, b, k, .. } => {
                step = Step::Binary {
                    a,
                    b,
                    op: BinOp::SmoothIntersection { k: *k },
                };
            }

            SdfNode::SmoothSubtraction { a, b, k, .. } => {
                step = Step::Binary {
                    a,
                    b,
                    op: BinOp::SmoothSubtraction { k: *k },
                };
            }

            SdfNode::ChamferUnion { a, b, r, .. } => {
                step = Step::Binary {
                    a,
                    b,
                    op: BinOp::ChamferUnion { r: *r },
                };
            }

            SdfNode::ChamferIntersection { a, b, r, .. } => {
                step = Step::Binary {
                    a,
                    b,
                    op: BinOp::ChamferIntersection { r: *r },
                };
            }

            SdfNode::ChamferSubtraction { a, b, r, .. } => {
                step = Step::Binary {
                    a,
                    b,
                    op: BinOp::ChamferSubtraction { r: *r },
                };
            }

            SdfNode::StairsUnion { a, b, r, n, .. } => {
                step = Step::Binary {
                    a,
                    b,
                    op: BinOp::StairsUnion { r: *r, n: *n },
                };
            }

            SdfNode::StairsIntersection { a, b, r, n, .. } => {
                step = Step::Binary {
                    a,
                    b,
                    op: BinOp::StairsIntersection { r: *r, n: *n },
                };
            }

            SdfNode::StairsSubtraction { a, b, r, n, .. } => {
                step = Step::Binary {
                    a,
                    b,
                    op: BinOp::StairsSubtraction { r: *r, n: *n },
                };
            }

            SdfNode::XOR { a, b, .. } => {
                step = Step::Binary {
                    a,
                    b,
                    op: BinOp::Xor,
                };
            }

            SdfNode::Morph { a, b, t, .. } => {
                step = Step::Binary {
                    a,
                    b,
                    op: BinOp::Morph { t: *t },
                };
            }

            SdfNode::ColumnsUnion { a, b, r, n, .. } => {
                step = Step::Binary {
                    a,
                    b,
                    op: BinOp::ColumnsUnion { r: *r, n: *n },
                };
            }

            SdfNode::ColumnsIntersection { a, b, r, n, .. } => {
                step = Step::Binary {
                    a,
                    b,
                    op: BinOp::ColumnsIntersection { r: *r, n: *n },
                };
            }

            SdfNode::ColumnsSubtraction { a, b, r, n, .. } => {
                step = Step::Binary {
                    a,
                    b,
                    op: BinOp::ColumnsSubtraction { r: *r, n: *n },
                };
            }

            SdfNode::Pipe { a, b, r, .. } => {
                step = Step::Binary {
                    a,
                    b,
                    op: BinOp::Pipe { r: *r },
                };
            }

            SdfNode::Engrave { a, b, r, .. } => {
                step = Step::Binary {
                    a,
                    b,
                    op: BinOp::Engrave { r: *r },
                };
            }

            SdfNode::Groove { a, b, ra, rb, .. } => {
                step = Step::Binary {
                    a,
                    b,
                    op: BinOp::Groove { ra: *ra, rb: *rb },
                };
            }

            SdfNode::Tongue { a, b, ra, rb, .. } => {
                step = Step::Binary {
                    a,
                    b,
                    op: BinOp::Tongue { ra: *ra, rb: *rb },
                };
            }

            // === Transforms ===
            // For transforms, we: emit transform, compile child, emit pop
            SdfNode::Translate { child, offset } => {
                let inst_idx = self.instructions.len();
                self.instructions
                    .push(Instruction::translate(offset.x, offset.y, offset.z));
                step = Step::Wrap { child, inst_idx };
            }

            SdfNode::Rotate { child, rotation } => {
                let inst_idx = self.instructions.len();
                self.instructions.push(Instruction::rotate(
                    rotation.x, rotation.y, rotation.z, rotation.w,
                ));
                step = Step::Wrap { child, inst_idx };
            }

            SdfNode::Scale { child, factor } => {
                let inst_idx = self.instructions.len();
                self.instructions.push(Instruction::scale(*factor));
                step = Step::Wrap { child, inst_idx };
            }

            SdfNode::ScaleNonUniform { child, factors } => {
                let inst_idx = self.instructions.len();
                self.instructions.push(Instruction::scale_non_uniform(
                    factors.x, factors.y, factors.z,
                ));
                step = Step::Wrap { child, inst_idx };
            }

            // === Modifiers ===
            SdfNode::Twist { child, strength } => {
                let inst_idx = self.instructions.len();
                self.instructions.push(Instruction::twist(*strength));
                step = Step::Wrap { child, inst_idx };
            }

            SdfNode::Bend { child, curvature } => {
                let inst_idx = self.instructions.len();
                self.instructions.push(Instruction::bend(*curvature));
                step = Step::Wrap { child, inst_idx };
            }

            SdfNode::RepeatInfinite { child, spacing } => {
                let inst_idx = self.instructions.len();
                self.instructions.push(Instruction::repeat_infinite(
                    spacing.x, spacing.y, spacing.z,
                ));
                step = Step::Wrap { child, inst_idx };
            }

            SdfNode::RepeatCells {
                child,
                spacing,
                count,
                mirror,
                ..
            } => {
                // spacing and count were checked by validate_for_compile
                let inst_idx = self.instructions.len();
                self.instructions
                    .push(Instruction::repeat_cells(*spacing, *count, *mirror));
                step = Step::Wrap { child, inst_idx };
            }

            SdfNode::RepeatFinite {
                child,
                count,
                spacing,
            } => {
                let inst_idx = self.instructions.len();
                self.instructions.push(Instruction::repeat_finite(
                    count[0] as f32,
                    count[1] as f32,
                    count[2] as f32,
                    spacing.x,
                    spacing.y,
                    spacing.z,
                ));
                step = Step::Wrap { child, inst_idx };
            }

            SdfNode::Noise {
                child,
                amplitude,
                frequency,
                seed,
            } => {
                // Noise is a post-processing modifier that adds noise to the distance
                let inst_idx = self.instructions.len();
                self.instructions
                    .push(Instruction::noise(*amplitude, *frequency, *seed));
                step = Step::Wrap { child, inst_idx };
            }

            SdfNode::Round { child, radius } => {
                let inst_idx = self.instructions.len();
                self.instructions.push(Instruction::round(*radius));
                step = Step::Wrap { child, inst_idx };
            }

            SdfNode::Onion { child, thickness } => {
                let inst_idx = self.instructions.len();
                self.instructions.push(Instruction::onion(*thickness));
                step = Step::Wrap { child, inst_idx };
            }

            SdfNode::Elongate { child, amount } => {
                let inst_idx = self.instructions.len();
                self.instructions
                    .push(Instruction::elongate(amount.x, amount.y, amount.z));
                step = Step::Wrap { child, inst_idx };
            }

            SdfNode::Mirror { child, axes } => {
                let inst_idx = self.instructions.len();
                self.instructions
                    .push(Instruction::mirror(axes.x, axes.y, axes.z));
                step = Step::Wrap { child, inst_idx };
            }

            SdfNode::OctantMirror { child } => {
                let inst_idx = self.instructions.len();
                self.instructions.push(Instruction::octant_mirror());
                step = Step::Wrap { child, inst_idx };
            }

            SdfNode::Revolution { child, offset } => {
                let inst_idx = self.instructions.len();
                self.instructions.push(Instruction::revolution(*offset));
                step = Step::Wrap { child, inst_idx };
            }

            SdfNode::Extrude { child, half_height } => {
                let inst_idx = self.instructions.len();
                self.instructions.push(Instruction::extrude(*half_height));
                step = Step::Wrap { child, inst_idx };
            }

            SdfNode::SweepBezier { child, p0, p1, p2 } => {
                let inst_idx = self.instructions.len();
                self.instructions.push(Instruction::sweep_bezier(
                    p0.x, p0.y, p1.x, p1.y, p2.x, p2.y,
                ));
                step = Step::Wrap { child, inst_idx };
            }

            SdfNode::Taper {
                child,
                factor,
                reach,
            } => {
                let inst_idx = self.instructions.len();
                self.instructions.push(Instruction::taper(*factor, *reach));
                step = Step::Wrap { child, inst_idx };
            }

            SdfNode::Displacement { child, strength } => {
                let inst_idx = self.instructions.len();
                self.instructions.push(Instruction::displacement(*strength));
                step = Step::Wrap { child, inst_idx };
            }

            // Phase 27: SineDisplacement (= bytecode 経路は未実装、 raymarch は eval/mod.rs 直接経路使用)
            // 注: 現状 Displacement opcode (freq=5 固定) で fallback、 frequency 引数は無視される
            // raymarch_batch_parallel は src/eval/mod.rs::eval を使うため bytecode 経路は不要
            SdfNode::SineDisplacement {
                child,
                amplitude,
                frequency,
            } => {
                let inst_idx = self.instructions.len();
                self.instructions.push(Instruction::sine_displacement(
                    *amplitude,
                    frequency.x,
                    frequency.y,
                    frequency.z,
                ));
                step = Step::Wrap { child, inst_idx };
            }

            SdfNode::PolarRepeat { child, count } => {
                let inst_idx = self.instructions.len();
                self.instructions
                    .push(Instruction::polar_repeat(*count as f32));
                step = Step::Wrap { child, inst_idx };
            }

            // WithMaterial is transparent for distance evaluation
            SdfNode::WithMaterial { child, .. } | SdfNode::Pose { child } => {
                step = Step::Pass(child);
            }

            // === 2D Primitives ===
            SdfNode::Circle2D {
                radius,
                half_height,
            } => {
                self.instructions
                    .push(Instruction::circle_2d(*radius, *half_height));
            }

            SdfNode::Rect2D {
                half_extents,
                half_height,
            } => {
                self.instructions
                    .push(Instruction::rect_2d(*half_extents, *half_height));
            }

            SdfNode::Segment2D {
                a,
                b,
                thickness,
                half_height,
            } => {
                self.instructions
                    .push(Instruction::segment_2d(*a, *b, *thickness, *half_height));
            }

            SdfNode::Loft {
                axis,
                up,
                harmonics,
                rows,
                caps,
                bounds,
            } => {
                let (sec, caps) = (
                    crate::primitives::loft::LoftSection::Polar(*harmonics),
                    *caps,
                );
                let flat =
                    crate::primitives::loft::flatten(axis, *up, sec, rows, &[], caps, bounds);
                let (aux_off, aux_len) = self.push_aux(&flat);
                let mut inst = Instruction::loft();
                inst.aux_offset = aux_off;
                inst.aux_len = aux_len;
                self.instructions.push(inst);
            }

            SdfNode::LoftCurves {
                axis,
                up,
                section_points,
                points,
                knots,
                caps,
                bounds,
            } => {
                let sec = crate::primitives::loft::LoftSection::Curve(*section_points);
                let flat = crate::primitives::loft::flatten(
                    axis,
                    *up,
                    sec,
                    points,
                    knots,
                    [caps[0][0], caps[1][0]],
                    bounds,
                );
                let (aux_off, aux_len) = self.push_aux(&flat);
                let mut inst = Instruction::loft();
                inst.aux_offset = aux_off;
                inst.aux_len = aux_len;
                self.instructions.push(inst);
            }

            SdfNode::Polygon2D {
                vertices,
                half_height,
            } => {
                // Serialize vertices as flat [x0, y0, x1, y1, ...] into aux_data
                let flat: Vec<f32> = vertices.iter().flat_map(|v| [v.x, v.y]).collect();
                let (aux_off, aux_len) = self.push_aux(&flat);
                let mut inst = Instruction::polygon_2d(*half_height);
                inst.aux_offset = aux_off;
                inst.aux_len = aux_len;
                self.instructions.push(inst);
            }

            SdfNode::RoundedRect2D {
                half_extents,
                round_radius,
                half_height,
            } => {
                self.instructions.push(Instruction::rounded_rect_2d(
                    *half_extents,
                    *round_radius,
                    *half_height,
                ));
            }

            SdfNode::Annular2D {
                outer_radius,
                thickness,
                half_height,
            } => {
                self.instructions.push(Instruction::annular_2d(
                    *outer_radius,
                    *thickness,
                    *half_height,
                ));
            }

            // Terrain has no bytecode law yet (FBM heightfield lives only in the tree
            // evaluator); rejected by `validate_for_compile` so this arm is unreachable.
            SdfNode::Terrain { .. } => self.refuse("Terrain"),

            // === ExpSmooth operations ===
            SdfNode::ExpSmoothUnion { a, b, k, .. } => {
                step = Step::Binary {
                    a,
                    b,
                    op: BinOp::ExpSmoothUnion { k: *k },
                };
            }

            SdfNode::ExpSmoothIntersection { a, b, k, .. } => {
                step = Step::Binary {
                    a,
                    b,
                    op: BinOp::ExpSmoothIntersection { k: *k },
                };
            }

            SdfNode::ExpSmoothSubtraction { a, b, k, .. } => {
                step = Step::Binary {
                    a,
                    b,
                    op: BinOp::ExpSmoothSubtraction { k: *k },
                };
            }

            SdfNode::SmoothBlend {
                a,
                b,
                k,
                kernel,
                mode,
                ..
            } => {
                step = Step::Binary {
                    a,
                    b,
                    op: BinOp::SmoothBlend {
                        k: *k,
                        kernel: *kernel,
                        mode: *mode,
                    },
                };
            }

            // === Shear modifier (point transform) ===
            SdfNode::Shear { child, shear } => {
                let inst_idx = self.instructions.len();
                self.instructions.push(Instruction::shear(*shear));
                step = Step::Wrap { child, inst_idx };
            }

            // === Animated modifier (passthrough) ===
            SdfNode::Animated { child, .. } => {
                step = Step::Pass(child);
            }

            // === New Transforms (7 variants) ===
            SdfNode::ProjectiveTransform {
                child,
                inv_matrix,
                lipschitz_bound,
            } => {
                let (aux_off, aux_len) = self.push_aux(inv_matrix);
                let inst_idx = self.instructions.len();
                let mut inst = Instruction::projective_transform(*lipschitz_bound);
                inst.aux_offset = aux_off;
                inst.aux_len = aux_len;
                self.instructions.push(inst);
                step = Step::Wrap { child, inst_idx };
            }

            SdfNode::LatticeDeform {
                child,
                control_points,
                nx,
                ny,
                nz,
                bbox_min,
                bbox_max,
            } => {
                // Serialize: [nx, ny, nz, bbox_min.x/y/z, bbox_max.x/y/z, cp0.x, cp0.y, cp0.z, ...]
                let mut aux = Vec::with_capacity(9 + control_points.len() * 3);
                aux.push(*nx as f32);
                aux.push(*ny as f32);
                aux.push(*nz as f32);
                aux.push(bbox_min.x);
                aux.push(bbox_min.y);
                aux.push(bbox_min.z);
                aux.push(bbox_max.x);
                aux.push(bbox_max.y);
                aux.push(bbox_max.z);
                for cp in control_points {
                    aux.push(cp.x);
                    aux.push(cp.y);
                    aux.push(cp.z);
                }
                let (aux_off, aux_len) = self.push_aux(&aux);
                let inst_idx = self.instructions.len();
                let mut inst = Instruction::lattice_deform();
                inst.aux_offset = aux_off;
                inst.aux_len = aux_len;
                self.instructions.push(inst);
                step = Step::Wrap { child, inst_idx };
            }

            SdfNode::GridWarp { .. } => self.refuse("GridWarp"),
            SdfNode::BellPull { .. } => self.refuse("BellPull"),
            SdfNode::ProfiledBar(..) => self.refuse("ProfiledBar"),
            SdfNode::BentSectionStack(..) => self.refuse("BentSectionStack"),
            SdfNode::JoinAround { .. } => self.refuse("JoinAround"),
            SdfNode::BranchJoin { .. } => self.refuse("BranchJoin"),
            SdfNode::TwistStop { .. } => self.refuse("TwistStop"),
            SdfNode::RotationByHeight { .. } => self.refuse("RotationByHeight"),
            SdfNode::AddByPlace { .. } => self.refuse("AddByPlace"),

            SdfNode::SdfSkinning { child, bones } => {
                // Serialize: [bone_count, (inv_bind_pose[16], current_pose[16], weight) × N]
                let mut aux = Vec::with_capacity(1 + bones.len() * 33);
                aux.push(bones.len() as f32);
                for bone in bones {
                    aux.extend_from_slice(&bone.inv_bind_pose);
                    aux.extend_from_slice(&bone.current_pose);
                    aux.push(bone.weight);
                }
                let (aux_off, aux_len) = self.push_aux(&aux);
                let inst_idx = self.instructions.len();
                let mut inst = Instruction::sdf_skinning();
                inst.aux_offset = aux_off;
                inst.aux_len = aux_len;
                self.instructions.push(inst);
                step = Step::Wrap { child, inst_idx };
            }

            // === New Modifiers (4 variants) ===
            SdfNode::IcosahedralSymmetry { child } => {
                let inst_idx = self.instructions.len();
                self.instructions.push(Instruction::icosahedral_symmetry());
                step = Step::Wrap { child, inst_idx };
            }

            SdfNode::IFS {
                child,
                transforms,
                iterations,
            } => {
                // Serialize: [transform_count, mat4[0..16], mat4[16..32], ...]
                let mut aux = Vec::with_capacity(1 + transforms.len() * 16);
                aux.push(transforms.len() as f32);
                for t in transforms {
                    aux.extend_from_slice(t);
                }
                let (aux_off, aux_len) = self.push_aux(&aux);
                let inst_idx = self.instructions.len();
                let mut inst = Instruction::ifs(*iterations);
                inst.aux_offset = aux_off;
                inst.aux_len = aux_len;
                self.instructions.push(inst);
                step = Step::Wrap { child, inst_idx };
            }

            SdfNode::HeightmapDisplacement {
                child,
                heightmap,
                width,
                height,
                amplitude,
                scale,
            } => {
                // Serialize: [width, height, heightmap_data...]
                let mut aux = Vec::with_capacity(2 + heightmap.len());
                aux.push(*width as f32);
                aux.push(*height as f32);
                aux.extend_from_slice(heightmap);
                let (aux_off, aux_len) = self.push_aux(&aux);
                let inst_idx = self.instructions.len();
                let mut inst = Instruction::heightmap_displacement(*amplitude, *scale);
                inst.aux_offset = aux_off;
                inst.aux_len = aux_len;
                self.instructions.push(inst);
                step = Step::Wrap { child, inst_idx };
            }

            SdfNode::SurfaceRoughness {
                child,
                frequency,
                amplitude,
                octaves,
            } => {
                let inst_idx = self.instructions.len();
                self.instructions.push(Instruction::surface_roughness(
                    *frequency, *amplitude, *octaves,
                ));
                step = Step::Wrap { child, inst_idx };
            }
        }
        step
    }
}

/// Maximum stack depth for value stack (must match eval.rs / eval_simd.rs).
const MAX_VALUE_STACK: usize = 64;
/// Maximum stack depth for coordinate transform stack.
const MAX_COORD_STACK: usize = 32;

/// Compute the maximum value stack depth and coordinate stack depth required
/// to evaluate the given SDF tree.
///
/// Returns `(value_depth, coord_depth)`.
pub fn compute_stack_depths(node: &SdfNode) -> (usize, usize) {
    depths_rec(node, 0, DEPTHS_NATIVE_LEVELS)
}

/// Levels `depths_rec` recurses natively before it hands a subtree to `depths_iter` (largest frame
/// 320 B, arm64 debug; 184 keeps one walk within 64 KiB with a tenth to spare)
pub const DEPTHS_NATIVE_LEVELS: u32 = 184;

/// The depths of `node` at `depth` levels below the root: native recursion for the first
/// `native_levels` levels, the work-stack loop below that (both read `depth_step`;
/// `native_levels` is `DEPTHS_NATIVE_LEVELS` except in the test that runs both drivers alone)
pub fn depths_rec(node: &SdfNode, depth: u32, native_levels: u32) -> (usize, usize) {
    if depth >= native_levels {
        return depths_iter(node);
    }
    match depth_step(node) {
        DepthStep::Leaf => (1, 0),
        DepthStep::Pass(child) => depths_rec(child, depth + 1, native_levels),
        DepthStep::Wrap(child) => {
            let (vc, cc) = depths_rec(child, depth + 1, native_levels);
            (vc, 1 + cc)
        }
        DepthStep::Two(a, b) => {
            let (va, ca) = depths_rec(a, depth + 1, native_levels);
            let (vb, cb) = depths_rec(b, depth + 1, native_levels);
            // left is evaluated first, leaving 1 value; then right is evaluated on top
            (va.max(1 + vb), ca.max(cb))
        }
    }
}

/// The depths of `node` without recursing
// out of line: it runs only past the native levels, and the gate checks by name that it does
// not call itself
#[inline(never)]
fn depths_iter(node: &SdfNode) -> (usize, usize) {
    // without recursing: down the first children to a leaf, keeping what each node owes on a
    // work stack (two operands: max(left, 1 + right) and max of the coordinate depths; a
    // transform: one more coordinate frame; a pass-through owes nothing)
    let mut owed: WorkStack<DepthOwed<'_>, 128> = WorkStack::new();
    let mut node = node;
    loop {
        let mut d = loop {
            match depth_step(node) {
                DepthStep::Leaf => break (1, 0),
                DepthStep::Pass(child) => node = child,
                DepthStep::Wrap(child) => {
                    owed.push(DepthOwed::Wrap);
                    node = child;
                }
                DepthStep::Two(a, b) => {
                    owed.push(DepthOwed::Second(b));
                    node = a;
                }
            }
        };
        loop {
            match owed.pop() {
                None => return d,
                Some(DepthOwed::Second(b)) => {
                    // the left operand's depths ride with the combine they are owed to
                    owed.push(DepthOwed::Two(d));
                    node = b;
                    break;
                }
                Some(DepthOwed::Two((va, ca))) => {
                    let (vb, cb) = d;
                    // left is evaluated first, leaving 1 value; then right is evaluated on top
                    d = (va.max(1 + vb), ca.max(cb));
                }
                Some(DepthOwed::Wrap) => d = (d.0, 1 + d.1),
            }
        }
    }
}

/// How `compute_stack_depths` combines a node's children
enum DepthStep<'a> {
    /// pushes one value, no coordinate frame
    Leaf,
    /// two operands evaluated in order, consumed into one value
    Two(&'a SdfNode, &'a SdfNode),
    /// one child inside one more coordinate frame
    Wrap(&'a SdfNode),
    /// one child, nothing added
    Pass(&'a SdfNode),
}

/// What `compute_stack_depths` still owes, innermost last
enum DepthOwed<'a> {
    /// the depths of this second operand
    Second(&'a SdfNode),
    /// combine the left operand's depths (carried here) with the right's
    Two((usize, usize)),
    /// one more coordinate frame
    Wrap,
}

/// The step of one node of `compute_stack_depths`
#[cfg_attr(not(debug_assertions), inline(always))]
fn depth_step(node: &SdfNode) -> DepthStep<'_> {
    match node {
        // Primitives push 1 value onto the value stack, no coord push
        SdfNode::Sphere { .. }
        | SdfNode::Box3d { .. }
        | SdfNode::Cylinder { .. }
        | SdfNode::Torus { .. }
        | SdfNode::Plane { .. }
        | SdfNode::Capsule { .. }
        | SdfNode::Cone { .. }
        | SdfNode::Ellipsoid { .. }
        | SdfNode::RoundedCone { .. }
        | SdfNode::Pyramid { .. }
        | SdfNode::Octahedron { .. }
        | SdfNode::HexPrism { .. }
        | SdfNode::Link { .. }
        | SdfNode::Triangle { .. }
        | SdfNode::Bezier { .. }
        | SdfNode::RoundedBox { .. }
        | SdfNode::CappedCone { .. }
        | SdfNode::CappedTorus { .. }
        | SdfNode::TriangularPrism { .. }
        | SdfNode::CutSphere { .. }
        | SdfNode::CutHollowSphere { .. }
        | SdfNode::DeathStar { .. }
        | SdfNode::SolidAngle { .. }
        | SdfNode::Rhombus { .. }
        | SdfNode::Horseshoe { .. }
        | SdfNode::Vesica { .. }
        | SdfNode::InfiniteCylinder { .. }
        | SdfNode::InfiniteCone { .. }
        | SdfNode::Gyroid { .. }
        | SdfNode::Heart { .. }
        | SdfNode::Tube { .. }
        | SdfNode::Barrel { .. }
        | SdfNode::Diamond { .. }
        | SdfNode::ChamferedCube { .. }
        | SdfNode::SchwarzP { .. }
        | SdfNode::Superellipsoid { .. }
        | SdfNode::RoundedX { .. }
        | SdfNode::Pie { .. }
        | SdfNode::Trapezoid { .. }
        | SdfNode::Parallelogram { .. }
        | SdfNode::Tunnel { .. }
        | SdfNode::UnevenCapsule { .. }
        | SdfNode::Egg { .. }
        | SdfNode::ArcShape { .. }
        | SdfNode::Moon { .. }
        | SdfNode::CrossShape { .. }
        | SdfNode::BlobbyCross { .. }
        | SdfNode::ParabolaSegment { .. }
        | SdfNode::RegularPolygon { .. }
        | SdfNode::StarPolygon { .. }
        | SdfNode::Stairs { .. }
        | SdfNode::Helix { .. }
        | SdfNode::Tetrahedron { .. }
        | SdfNode::Dodecahedron { .. }
        | SdfNode::Icosahedron { .. }
        | SdfNode::TruncatedOctahedron { .. }
        | SdfNode::TruncatedIcosahedron { .. }
        | SdfNode::BoxFrame { .. }
        | SdfNode::DiamondSurface { .. }
        | SdfNode::Neovius { .. }
        | SdfNode::Lidinoid { .. }
        | SdfNode::IWP { .. }
        | SdfNode::FRD { .. }
        | SdfNode::FischerKochS { .. }
        | SdfNode::PMY { .. }
        | SdfNode::Circle2D { .. }
        | SdfNode::Rect2D { .. }
        | SdfNode::Segment2D { .. }
        | SdfNode::Polygon2D { .. }
        | SdfNode::Loft { .. }
        | SdfNode::LoftCurves { .. }
        | SdfNode::RoundedRect2D { .. }
        | SdfNode::Annular2D { .. }
        | SdfNode::Terrain { .. } => DepthStep::Leaf,

        // Binary operations: compile left, then right (both on stack), then consume 2 → produce 1.
        // Peak value depth = max(left_depth, left_result + right_depth)
        // where left_result = 1 (left subtree leaves one value on stack).
        SdfNode::Union { a, b }
        | SdfNode::Intersection { a, b }
        | SdfNode::Subtraction { a, b }
        | SdfNode::SmoothUnion { a, b, .. }
        | SdfNode::SmoothIntersection { a, b, .. }
        | SdfNode::SmoothSubtraction { a, b, .. }
        | SdfNode::ChamferUnion { a, b, .. }
        | SdfNode::ChamferIntersection { a, b, .. }
        | SdfNode::ChamferSubtraction { a, b, .. }
        | SdfNode::StairsUnion { a, b, .. }
        | SdfNode::StairsIntersection { a, b, .. }
        | SdfNode::StairsSubtraction { a, b, .. }
        | SdfNode::XOR { a, b }
        | SdfNode::Morph { a, b, .. }
        | SdfNode::ColumnsUnion { a, b, .. }
        | SdfNode::ColumnsIntersection { a, b, .. }
        | SdfNode::ColumnsSubtraction { a, b, .. }
        | SdfNode::Pipe { a, b, .. }
        | SdfNode::Engrave { a, b, .. }
        | SdfNode::Groove { a, b, .. }
        | SdfNode::Tongue { a, b, .. }
        | SdfNode::ExpSmoothUnion { a, b, .. }
        | SdfNode::ExpSmoothIntersection { a, b, .. }
        | SdfNode::ExpSmoothSubtraction { a, b, .. }
        | SdfNode::SmoothBlend { a, b, .. } => DepthStep::Two(a, b),

        // Transforms: push 1 coord frame, evaluate child, pop coord frame.
        // Value depth = child's value depth.
        // Coord depth = 1 + child's coord depth.
        SdfNode::Translate { child, .. }
        | SdfNode::Rotate { child, .. }
        | SdfNode::Scale { child, .. }
        | SdfNode::ScaleNonUniform { child, .. }
        | SdfNode::Twist { child, .. }
        | SdfNode::Bend { child, .. }
        | SdfNode::RepeatInfinite { child, .. }
        | SdfNode::RepeatFinite { child, .. }
        | SdfNode::RepeatCells { child, .. }
        | SdfNode::Noise { child, .. }
        | SdfNode::Elongate { child, .. }
        | SdfNode::Mirror { child, .. }
        | SdfNode::OctantMirror { child }
        | SdfNode::Revolution { child, .. }
        | SdfNode::Extrude { child, .. }
        | SdfNode::SweepBezier { child, .. }
        | SdfNode::Taper { child, .. }
        | SdfNode::Displacement { child, .. }
        | SdfNode::SineDisplacement { child, .. }
        | SdfNode::PolarRepeat { child, .. }
        | SdfNode::Animated { child, .. }
        | SdfNode::Shear { child, .. }
        | SdfNode::ProjectiveTransform { child, .. }
        | SdfNode::LatticeDeform { child, .. }
        | SdfNode::SdfSkinning { child, .. }
        | SdfNode::IcosahedralSymmetry { child }
        | SdfNode::IFS { child, .. }
        | SdfNode::HeightmapDisplacement { child, .. }
        | SdfNode::SurfaceRoughness { child, .. } => DepthStep::Wrap(child),

        // Modifiers that don't push a coord frame (value-only modifiers)
        SdfNode::Round { child, .. }
        | SdfNode::Onion { child, .. }
        | SdfNode::WithMaterial { child, .. }
        | SdfNode::Pose { child } => DepthStep::Pass(child),

        // leaves not listed above push one value
        SdfNode::RoundedCylinder { .. }
        | SdfNode::MetricBall { .. }
        | SdfNode::SectionStack { .. }
        | SdfNode::SmoothSectionStack { .. } => DepthStep::Leaf,
        // refused by the compiler (no bytecode)
        SdfNode::GridWarp { .. }
        | SdfNode::BellPull { .. }
        | SdfNode::ProfiledBar(..)
        | SdfNode::BentSectionStack(..)
        | SdfNode::JoinAround { .. }
        | SdfNode::BranchJoin { .. }
        | SdfNode::TwistStop { .. }
        | SdfNode::RotationByHeight { .. }
        | SdfNode::AddByPlace { .. } => DepthStep::Leaf,
        // compiled as a binary operator: inner first, outer second
        SdfNode::MetricBlend { inner, outer, .. } => DepthStep::Two(inner, outer),
    }
}

/// Recursively validate that all nodes in the tree are supported by the bytecode compiler.
///
/// Kept out of line (once per compile): the stack budget gate checks in the release binary that
/// this loop does not call itself, which needs its symbol.
#[inline(never)]
fn validate_for_compile(node: &SdfNode) -> Result<(), CompileError> {
    // depth first, left before right, without recursing: the first refusal found is reported
    let mut next: WorkStack<&SdfNode, 128> = WorkStack::new();
    let mut node = node;
    loop {
        match validate_node(node) {
            Children::Refused(e) => return Err(e),
            Children::One(child) => node = child,
            Children::Two(a, b) => {
                next.push(b);
                node = a;
            }
            Children::None => match next.pop() {
                Some(b) => node = b,
                None => return Ok(()),
            },
        }
    }
}

/// Run `check` on every node of `node`'s tree, depth first, stopping at its first error: the walk of
/// [`validate_for_compile`], for the entries that do not compile (the GPU evaluators). A node `validate_node`
/// refuses for another reason is passed over as a leaf (that refusal is the compiler's, not this walk's)
#[cfg(feature = "gpu")]
pub fn walk_tree<E>(
    node: &SdfNode,
    mut check: impl FnMut(&SdfNode) -> Result<(), E>,
) -> Result<(), E> {
    let mut next: WorkStack<&SdfNode, 128> = WorkStack::new();
    let mut node = node;
    loop {
        check(node)?;
        match validate_node(node) {
            Children::One(child) => node = child,
            Children::Two(a, b) => {
                next.push(b);
                node = a;
            }
            Children::None | Children::Refused(_) => match next.pop() {
                Some(b) => node = b,
                None => return Ok(()),
            },
        }
    }
}

/// What `validate_node` found at a node: the refusal, or the children checked next
enum Children<'a> {
    Refused(CompileError),
    None,
    One(&'a SdfNode),
    Two(&'a SdfNode, &'a SdfNode),
}

/// Check one node; say which children are checked next
fn validate_node(node: &SdfNode) -> Children<'_> {
    match node {
        // a literal staircase can carry a count over the contract (primitives::MAX_STAIR_STEPS)
        SdfNode::Stairs { n_steps, .. } => {
            if let Err(e) = crate::primitives::check_stair_steps(*n_steps) {
                return Children::Refused(CompileError::UnsupportedPrimitive(e.to_string()));
            }
            return Children::None;
        }
        // a literal node can carry an invalid spacing or count (the batch-2 fields
        // cannot be set): refused with the RepeatCellsError's text
        SdfNode::RepeatCells { child, .. } => {
            if let Err(e) = node.validate_repeat_cells() {
                return Children::Refused(CompileError::UnsupportedPrimitive(e.to_string()));
            }
            return Children::One(child);
        }
        // Metric nodes: four and five params respectively, both within the
        // instruction's seven slots, and both have a VM law.
        SdfNode::MetricBall { .. } => {}
        SdfNode::MetricBlend { inner, outer, .. } => {
            return Children::Two(inner, outer);
        }
        // Unsupported primitives (exceed params[6] limit)
        SdfNode::Triangle { .. } => {
            return Children::Refused(CompileError::UnsupportedPrimitive("Triangle".into()));
        }
        // no bytecode law yet (its levels and loops live in aux data, the next step): refused, not
        // compiled to a stand-in
        SdfNode::SectionStack(_) => {
            return Children::Refused(CompileError::UnsupportedPrimitive("SectionStack".into()));
        }
        // no bytecode law yet (the levels and loops go to aux data next): refused, not compiled to a stand-in
        SdfNode::SmoothSectionStack(_) => {
            return Children::Refused(CompileError::UnsupportedPrimitive(
                "SmoothSectionStack".into(),
            ));
        }
        SdfNode::Bezier { .. } => {
            return Children::Refused(CompileError::UnsupportedPrimitive("Bezier".into()));
        }
        // Unsupported: the grid's maps are not carried by the bytecode (evaluated by `eval` and
        // by the WGSL transpiler, which reads them from the node data buffer)
        SdfNode::GridWarp { .. } => {
            return Children::Refused(CompileError::UnsupportedPrimitive("GridWarp".into()));
        }
        // Unsupported: evaluated by `eval` and written by the shader transpilers
        SdfNode::BellPull { .. } => {
            return Children::Refused(CompileError::UnsupportedPrimitive("BellPull".into()));
        }
        SdfNode::ProfiledBar(..) => {
            return Children::Refused(CompileError::UnsupportedPrimitive("ProfiledBar".into()));
        }
        SdfNode::BentSectionStack(..) => {
            return Children::Refused(CompileError::UnsupportedPrimitive(
                "BentSectionStack".into(),
            ));
        }
        SdfNode::JoinAround { .. } => {
            return Children::Refused(CompileError::UnsupportedPrimitive("JoinAround".into()));
        }
        SdfNode::BranchJoin { .. } => {
            return Children::Refused(CompileError::UnsupportedPrimitive("BranchJoin".into()));
        }
        SdfNode::TwistStop { .. } => {
            return Children::Refused(CompileError::UnsupportedPrimitive("TwistStop".into()));
        }
        SdfNode::RotationByHeight { .. } => {
            return Children::Refused(CompileError::UnsupportedPrimitive(
                "RotationByHeight".into(),
            ));
        }
        SdfNode::AddByPlace { .. } => {
            return Children::Refused(CompileError::UnsupportedPrimitive("AddByPlace".into()));
        }
        // Unsupported: no bytecode law (previously compiled to a silent sphere)
        SdfNode::Terrain { .. } => {
            return Children::Refused(CompileError::UnsupportedPrimitive("Terrain".into()));
        }
        // Binary operations — validate both children
        SdfNode::Union { a, b }
        | SdfNode::Intersection { a, b }
        | SdfNode::Subtraction { a, b }
        | SdfNode::SmoothUnion { a, b, .. }
        | SdfNode::SmoothIntersection { a, b, .. }
        | SdfNode::SmoothSubtraction { a, b, .. }
        | SdfNode::ChamferUnion { a, b, .. }
        | SdfNode::ChamferIntersection { a, b, .. }
        | SdfNode::ChamferSubtraction { a, b, .. }
        | SdfNode::StairsUnion { a, b, .. }
        | SdfNode::StairsIntersection { a, b, .. }
        | SdfNode::StairsSubtraction { a, b, .. }
        | SdfNode::XOR { a, b }
        | SdfNode::Morph { a, b, .. }
        | SdfNode::ColumnsUnion { a, b, .. }
        | SdfNode::ColumnsIntersection { a, b, .. }
        | SdfNode::ColumnsSubtraction { a, b, .. }
        | SdfNode::Pipe { a, b, .. }
        | SdfNode::Engrave { a, b, .. }
        | SdfNode::Groove { a, b, .. }
        | SdfNode::Tongue { a, b, .. }
        | SdfNode::ExpSmoothUnion { a, b, .. }
        | SdfNode::ExpSmoothIntersection { a, b, .. }
        | SdfNode::ExpSmoothSubtraction { a, b, .. }
        | SdfNode::SmoothBlend { a, b, .. } => {
            return Children::Two(a, b);
        }
        // Transforms and modifiers — validate child
        SdfNode::Translate { child, .. }
        | SdfNode::Rotate { child, .. }
        | SdfNode::Scale { child, .. }
        | SdfNode::ScaleNonUniform { child, .. }
        | SdfNode::Twist { child, .. }
        | SdfNode::Bend { child, .. }
        | SdfNode::RepeatInfinite { child, .. }
        | SdfNode::RepeatFinite { child, .. }
        | SdfNode::Noise { child, .. }
        | SdfNode::Round { child, .. }
        | SdfNode::Onion { child, .. }
        | SdfNode::Elongate { child, .. }
        | SdfNode::Mirror { child, .. }
        | SdfNode::OctantMirror { child }
        | SdfNode::Revolution { child, .. }
        | SdfNode::Extrude { child, .. }
        | SdfNode::SweepBezier { child, .. }
        | SdfNode::Taper { child, .. }
        | SdfNode::Displacement { child, .. }
        | SdfNode::SineDisplacement { child, .. }
        | SdfNode::PolarRepeat { child, .. }
        | SdfNode::WithMaterial { child, .. }
        | SdfNode::Pose { child }
        | SdfNode::Animated { child, .. }
        | SdfNode::Shear { child, .. }
        | SdfNode::ProjectiveTransform { child, .. }
        | SdfNode::LatticeDeform { child, .. }
        | SdfNode::SdfSkinning { child, .. }
        | SdfNode::IcosahedralSymmetry { child }
        | SdfNode::IFS { child, .. }
        | SdfNode::HeightmapDisplacement { child, .. }
        | SdfNode::SurfaceRoughness { child, .. } => {
            return Children::One(child);
        }
        // All supported primitives (leaf nodes, no children to validate)
        SdfNode::Sphere { .. }
        | SdfNode::Box3d { .. }
        | SdfNode::Cylinder { .. }
        | SdfNode::Torus { .. }
        | SdfNode::Plane { .. }
        | SdfNode::Capsule { .. }
        | SdfNode::Cone { .. }
        | SdfNode::Ellipsoid { .. }
        | SdfNode::RoundedCone { .. }
        | SdfNode::Pyramid { .. }
        | SdfNode::Octahedron { .. }
        | SdfNode::HexPrism { .. }
        | SdfNode::Link { .. }
        | SdfNode::RoundedBox { .. }
        | SdfNode::CappedCone { .. }
        | SdfNode::CappedTorus { .. }
        | SdfNode::RoundedCylinder { .. }
        | SdfNode::TriangularPrism { .. }
        | SdfNode::CutSphere { .. }
        | SdfNode::CutHollowSphere { .. }
        | SdfNode::DeathStar { .. }
        | SdfNode::SolidAngle { .. }
        | SdfNode::Rhombus { .. }
        | SdfNode::Horseshoe { .. }
        | SdfNode::Vesica { .. }
        | SdfNode::InfiniteCylinder { .. }
        | SdfNode::InfiniteCone { .. }
        | SdfNode::Gyroid { .. }
        | SdfNode::Heart { .. }
        | SdfNode::Tube { .. }
        | SdfNode::Barrel { .. }
        | SdfNode::Diamond { .. }
        | SdfNode::ChamferedCube { .. }
        | SdfNode::SchwarzP { .. }
        | SdfNode::Superellipsoid { .. }
        | SdfNode::RoundedX { .. }
        | SdfNode::Pie { .. }
        | SdfNode::Trapezoid { .. }
        | SdfNode::Parallelogram { .. }
        | SdfNode::Tunnel { .. }
        | SdfNode::UnevenCapsule { .. }
        | SdfNode::Egg { .. }
        | SdfNode::ArcShape { .. }
        | SdfNode::Moon { .. }
        | SdfNode::CrossShape { .. }
        | SdfNode::BlobbyCross { .. }
        | SdfNode::ParabolaSegment { .. }
        | SdfNode::RegularPolygon { .. }
        | SdfNode::StarPolygon { .. }
        | SdfNode::Helix { .. }
        | SdfNode::Tetrahedron { .. }
        | SdfNode::Dodecahedron { .. }
        | SdfNode::Icosahedron { .. }
        | SdfNode::TruncatedOctahedron { .. }
        | SdfNode::TruncatedIcosahedron { .. }
        | SdfNode::BoxFrame { .. }
        | SdfNode::DiamondSurface { .. }
        | SdfNode::Neovius { .. }
        | SdfNode::Lidinoid { .. }
        | SdfNode::IWP { .. }
        | SdfNode::FRD { .. }
        | SdfNode::FischerKochS { .. }
        | SdfNode::PMY { .. }
        | SdfNode::Circle2D { .. }
        | SdfNode::Rect2D { .. }
        | SdfNode::Segment2D { .. }
        | SdfNode::Polygon2D { .. }
        | SdfNode::Loft { .. }
        | SdfNode::LoftCurves { .. }
        | SdfNode::RoundedRect2D { .. }
        | SdfNode::Annular2D { .. } => {}
    }
    Children::None
}

#[cfg(test)]
mod tests {

    /// `MetricBlend` is compiled as a binary operator (inner first, outer second), so its
    /// stack depths are those of a `Union` over the same operands
    /// (oracle: the binary-operator rule `max(left, 1 + right)`, as for `Union`)
    #[test]
    fn metric_blend_stack_depths_match_binary_operator() {
        let deep = SdfNode::sphere(1.0)
            .union(SdfNode::sphere(0.5).union(SdfNode::sphere(0.25)))
            .translate(0.1, 0.0, 0.0);
        let other = SdfNode::sphere(0.3).union(SdfNode::box3d(0.1, 0.1, 0.1));
        for (inner, outer) in [(deep.clone(), other.clone()), (other, deep)] {
            let blend =
                SdfNode::metric_blend(inner.clone(), outer.clone(), glam::Vec3::ZERO, 1.0, 0.1);
            assert_eq!(
                compute_stack_depths(&blend),
                compute_stack_depths(&inner.union(outer)),
            );
        }
    }

    /// The first code after a list of codes that starts at 0 and has no gap.
    fn first_free(codes: &[u32]) -> f32 {
        for (i, c) in codes.iter().enumerate() {
            assert_eq!(
                *c as usize, i,
                "codes start at 0 and have no gap: {codes:?}"
            );
        }
        codes.len() as f32
    }

    /// A `SmoothBlend` instruction whose kernel / mode code the compiler never writes
    /// (a corrupted program) evaluates to NaN in the scalar and the SIMD tables: no
    /// guessed kernel, no panic. Valid codes still evaluate.
    #[test]
    fn undecodable_smooth_blend_instruction_evaluates_to_nan() {
        use crate::compiled::{eval_compiled, eval_compiled_simd, Vec3x8};
        use crate::operations::{BlendMode, SmoothKernel};
        let node = SdfNode::smooth_blend(
            SdfNode::sphere(0.6),
            SdfNode::box3d(0.5, 0.4, 0.3).translate(0.4, 0.0, 0.0),
            0.3,
            SmoothKernel::Quartic,
            BlendMode::Union,
        );
        let mut c = CompiledSdf::compile(&node);
        let p = glam::Vec3::new(0.2, 0.1, 0.0);
        assert!(eval_compiled(&c, p).is_finite());
        let i = c
            .instructions
            .iter()
            .position(|x| x.opcode == OpCode::SmoothBlend)
            .expect("the program has a SmoothBlend instruction");
        // the first codes no kernel and no mode has, from the enums' own lists
        let free_kernel = first_free(&SmoothKernel::ALL.map(SmoothKernel::code));
        let free_mode = first_free(
            &[
                BlendMode::Union,
                BlendMode::Intersection,
                BlendMode::Subtraction,
            ]
            .map(BlendMode::code),
        );
        for (k, m) in [
            (free_kernel, 0.0),
            (0.0, free_mode),
            (0.0, free_kernel),
            (free_kernel, free_mode),
            (0.5, 0.0),
            (0.0, -1.0),
            (f32::NAN, 0.0),
        ] {
            let mut bad = c.clone();
            bad.instructions[i].params[1] = k;
            bad.instructions[i].params[2] = m;
            assert!(eval_compiled(&bad, p).is_nan(), "scalar, codes {k} / {m}");
            let simd = eval_compiled_simd(&bad, Vec3x8::splat(p)).to_array();
            assert!(simd.iter().all(|d| d.is_nan()), "simd, codes {k} / {m}");
        }
        c.instructions[i].params[1] = 2.0;
        assert!(eval_compiled(&c, p).is_finite());
    }
    use super::super::opcode::OpCode;
    use super::*;

    /// One tree of each variant validate_for_compile refuses (the bytecode has no law for them),
    /// with the name its refusal carries
    fn refused_trees() -> Vec<(&'static str, SdfNode)> {
        use glam::{Vec2, Vec3};
        let ring = |n: usize, rx: f32, ry: f32| -> Vec<Vec2> {
            (0..n)
                .map(|i| {
                    let (s, c) =
                        alice_det_math::sin_cos(i as f32 / n as f32 * std::f32::consts::TAU);
                    Vec2::new(rx * c, ry * s)
                })
                .collect()
        };
        let identity_maps: Vec<f32> = (0..27)
            .flat_map(|_| [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0])
            .collect();
        let fade = crate::operations::Fade {
            of: crate::operations::FadeOf::Distance { point: Vec3::ZERO },
            from: 1.0,
            to: 0.2,
        };
        let around = crate::operations::JoinAroundData {
            width: 0.1,
            extra: 0.0,
            kernel: crate::operations::SmoothKernel::Cubic,
            fade,
            least: None,
            round: None,
            swell: None,
        };
        let span = |from, to| crate::operations::BranchFade { from, to };
        let side = |x| crate::operations::BranchSide {
            point: Vec3::new(x, 0.0, 0.0),
            width: 0.1,
            extra: 0.0,
            fade: span(0.5, 1.0),
            forward: Vec3::Z,
            front: span(0.0, 0.3),
            cut: 0.5,
            swell: crate::operations::BranchSwell {
                amount: 0.01,
                reach: 0.2,
                skin: 0.2,
                towards: Vec3::Y,
                turned: span(-0.1, 0.1),
                fade: span(0.5, 1.0),
            },
        };
        let branches = crate::operations::BranchJoin {
            sides: [side(0.3), side(-0.3)],
            cleft: crate::operations::BranchCleft {
                width: 0.1,
                extra: 0.0,
                full: 0.05,
                soften: 0.001,
                turn: 0.5,
                meet: 0.05,
                fade: span(0.3, 0.6),
            },
        };
        vec![
            (
                "Triangle",
                SdfNode::Triangle {
                    point_a: Vec3::X,
                    point_b: Vec3::Y,
                    point_c: Vec3::Z,
                },
            ),
            (
                "Bezier",
                SdfNode::Bezier {
                    point_a: Vec3::ZERO,
                    point_b: Vec3::Y,
                    point_c: Vec3::X,
                    radius: 0.1,
                },
            ),
            (
                "Terrain",
                SdfNode::Terrain {
                    scale: 1.3,
                    amplitude: 0.4,
                },
            ),
            (
                "SectionStack",
                SdfNode::section_stack(
                    vec![-0.4, 0.0, 0.4],
                    vec![
                        vec![ring(16, 0.3, 0.25)],
                        vec![ring(16, 0.35, 0.3)],
                        vec![ring(16, 0.2, 0.15)],
                    ],
                )
                .expect("a valid stack"),
            ),
            (
                "SmoothSectionStack",
                SdfNode::smooth_section_stack(
                    vec![-0.45, -0.15, 0.15, 0.45],
                    vec![
                        vec![ring(10, 0.3, 0.25)],
                        vec![ring(10, 0.35, 0.3)],
                        vec![ring(10, 0.3, 0.28)],
                        vec![ring(10, 0.2, 0.15)],
                    ],
                    0.01,
                    0.1,
                )
                .expect("a valid smooth stack"),
            ),
            (
                "GridWarp",
                SdfNode::box3d(0.5, 0.5, 0.5).grid_warp(
                    crate::transforms::GridWarp::new(crate::transforms::GridWarpData {
                        origin: [-2.0; 3],
                        cell: 2.0,
                        dims: [3, 3, 3],
                        maps: identity_maps,
                        reach: 1.0,
                        floor: Vec::new(),
                    })
                    .expect("a valid grid"),
                ),
            ),
            (
                "BellPull",
                SdfNode::box3d(0.5, 0.5, 0.5).bell_pull(
                    crate::transforms::BellPull::new(
                        [[0.3, 0.0, 0.25, 0.0], [-0.2, 0.4, -0.12, 0.18]],
                        0.5,
                    )
                    .expect("one to one"),
                ),
            ),
            (
                "ProfiledBar",
                SdfNode::profiled_bar(crate::primitives::ProfiledBar {
                    a: Vec3::ZERO,
                    b: Vec3::X,
                    radii: crate::primitives::BarRadii::Through([0.2, 0.3, 0.25, 0.2]),
                    bow: 0.1,
                    across: Vec3::Y,
                    flatten: 0.8,
                    ease: 0.1,
                    shortest: 1e-3,
                    divisor: crate::primitives::BarDivisor::Full,
                })
                .expect("a valid bar"),
            ),
            (
                "BentSectionStack",
                SdfNode::bent_section_stack(crate::primitives::BentSectionStackData {
                    rows: vec![
                        crate::primitives::SectionRow {
                            half_width: 0.4,
                            front: 0.3,
                            back: -0.3,
                            middle: 0.0,
                        };
                        5
                    ],
                    first: -1.0,
                    spacing: 0.5,
                    exponent: 2.0,
                    line: crate::primitives::BentLine {
                        start: 0.5,
                        length: 1.0,
                        angle: 0.5,
                        ease: 0.0,
                        depth: 0.0,
                    },
                    lowest: -1.0,
                    highest: 1.0,
                    end_join: 0.1,
                    reach: [0.2; 2],
                    inward: 0.0,
                    rest: [0.0; 2],
                    soft: None,
                })
                .expect("a valid stack"),
            ),
            (
                "JoinAround",
                SdfNode::sphere(0.3)
                    .join_around(SdfNode::box3d(0.5, 0.5, 0.5), around)
                    .expect("a valid join"),
            ),
            (
                "BranchJoin",
                SdfNode::branch_join(
                    SdfNode::sphere(0.5),
                    SdfNode::box3d(0.2, 0.9, 0.2).translate(0.3, -0.5, 0.0),
                    SdfNode::box3d(0.2, 0.9, 0.2).translate(-0.3, -0.5, 0.0),
                    branches,
                )
                .expect("a valid join"),
            ),
            (
                "TwistStop",
                SdfNode::box3d(0.5, 0.5, 0.5)
                    .twist_stop(crate::modifiers::TwistStop {
                        angle: 0.4,
                        start: -0.2,
                        length: 0.5,
                        ease: 0.1,
                    })
                    .expect("a valid turn"),
            ),
            (
                "AddByPlace",
                SdfNode::sphere(0.3)
                    .add_by_place(crate::operations::AddByPlaceData {
                        amount: 0.05,
                        fades: vec![fade],
                        other: None,
                    })
                    .expect("a valid fade"),
            ),
            (
                "RotationByHeight",
                SdfNode::box3d(0.5, 0.5, 0.5)
                    .rotation_by_height(crate::modifiers::RotationByHeight {
                        axis: crate::modifiers::HeightAxis::Level,
                        centre: Vec3::ZERO,
                        angle: 0.3,
                        from: -0.4,
                        to: 0.6,
                    })
                    .expect("a valid nod"),
            ),
        ]
    }

    #[test]
    fn every_refused_variant_is_an_unsupported_primitive_error() {
        let trees = refused_trees();
        assert_eq!(trees.len(), 14);
        for (name, node) in trees {
            // alone and under a union: the whole tree is refused
            for tree in [node.clone(), SdfNode::sphere(0.3).union(node)] {
                match CompiledSdf::try_compile(&tree) {
                    Err(CompileError::UnsupportedPrimitive(n)) => assert_eq!(n, name),
                    other => panic!("{name}: {other:?}"),
                }
            }
        }
    }

    #[test]
    fn the_compiler_refuses_without_validation_and_does_not_panic() {
        // validate_for_compile bypassed: the compiler itself must refuse, not panic
        for (name, node) in refused_trees() {
            for tree in [node.clone(), SdfNode::sphere(0.3).union(node)] {
                let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let mut c = Compiler::new();
                    c.compile_node(&tree);
                    c.refused
                }));
                let recorded = r.unwrap_or_else(|_| panic!("{name}: the compiler panicked"));
                match recorded {
                    Some(CompileError::UnsupportedPrimitive(n)) => assert_eq!(n, name),
                    other => panic!("{name}: the compiler recorded {other:?}"),
                }
            }
        }
    }

    #[test]
    fn test_compile_sphere() {
        let node = SdfNode::sphere(1.0);
        let compiled = CompiledSdf::compile(&node);

        assert_eq!(compiled.node_count, 1);
        assert_eq!(compiled.instruction_count(), 2); // sphere + end
        assert_eq!(compiled.instructions[0].opcode, OpCode::Sphere);
        assert_eq!(compiled.instructions[0].params[0], 1.0);
        assert_eq!(compiled.instructions[1].opcode, OpCode::End);
    }

    #[test]
    fn test_compile_union() {
        let a = SdfNode::sphere(1.0);
        let b = SdfNode::sphere(2.0);
        let node = a.union(b);
        let compiled = CompiledSdf::compile(&node);

        assert_eq!(compiled.node_count, 3);
        // sphere(1.0), sphere(2.0), union, end
        assert_eq!(compiled.instruction_count(), 4);
        assert_eq!(compiled.instructions[0].opcode, OpCode::Sphere);
        assert_eq!(compiled.instructions[1].opcode, OpCode::Sphere);
        assert_eq!(compiled.instructions[2].opcode, OpCode::Union);
        assert_eq!(compiled.instructions[3].opcode, OpCode::End);
    }

    #[test]
    fn test_compile_translate() {
        let node = SdfNode::sphere(1.0).translate(1.0, 2.0, 3.0);
        let compiled = CompiledSdf::compile(&node);

        // translate, sphere, pop_transform, end
        assert_eq!(compiled.instruction_count(), 4);
        assert_eq!(compiled.instructions[0].opcode, OpCode::Translate);
        assert_eq!(compiled.instructions[1].opcode, OpCode::Sphere);
        assert_eq!(compiled.instructions[2].opcode, OpCode::PopTransform);
        assert_eq!(compiled.instructions[3].opcode, OpCode::End);
    }

    #[test]
    fn test_compile_complex() {
        // sphere.subtract(box).translate
        let node = SdfNode::sphere(1.0)
            .subtract(SdfNode::box3d(0.5, 0.5, 0.5))
            .translate(1.0, 0.0, 0.0);
        let compiled = CompiledSdf::compile(&node);

        assert_eq!(compiled.node_count, 4);
        // translate, sphere, box, subtract, pop_transform, end
        assert_eq!(compiled.instruction_count(), 6);
    }

    #[test]
    fn test_memory_size() {
        let node = SdfNode::sphere(1.0);
        let compiled = CompiledSdf::compile(&node);

        // 2 instructions * 64 bytes = 128 bytes
        assert_eq!(compiled.memory_size(), 128);
    }

    /// Helper: compare compiled eval vs tree-walker eval at several points
    fn assert_roundtrip(node: &crate::types::SdfNode, tolerance: f32) {
        use crate::compiled::eval::eval_compiled;
        use crate::eval::eval;
        use glam::Vec3;

        let compiled = CompiledSdf::compile(node);
        let test_points = [
            Vec3::new(0.5, 0.3, 0.1),
            Vec3::new(-0.2, 0.8, -0.4),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 0.0),
        ];
        for pt in &test_points {
            let d_tree = eval(node, *pt);
            let d_compiled = eval_compiled(&compiled, *pt);
            assert!(
                (d_tree - d_compiled).abs() < tolerance,
                "Mismatch at {pt}: tree={d_tree}, compiled={d_compiled}"
            );
        }
    }

    #[test]
    fn test_roundtrip_icosahedral_symmetry() {
        let node = crate::types::SdfNode::sphere(1.0).icosahedral_symmetry();
        assert_roundtrip(&node, 1e-5);
    }

    #[test]
    fn test_roundtrip_surface_roughness() {
        let node = crate::types::SdfNode::sphere(1.0).surface_roughness(2.0, 0.05, 3);
        assert_roundtrip(&node, 1e-5);
    }

    #[test]
    fn test_roundtrip_heightmap_displacement() {
        // Simple 4x4 flat heightmap (all zeros = no displacement)
        let heightmap = vec![0.0f32; 16];
        let node =
            crate::types::SdfNode::sphere(1.0).heightmap_displacement(heightmap, 4, 4, 0.1, 1.0);
        assert_roundtrip(&node, 1e-5);
    }

    #[test]
    fn test_roundtrip_projective_transform() {
        // Identity inverse matrix
        #[rustfmt::skip]
        let identity = [
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ];
        let node = crate::types::SdfNode::sphere(1.0).projective_transform(identity, 1.0);
        assert_roundtrip(&node, 1e-5);
    }

    #[test]
    fn test_roundtrip_ifs() {
        // Single identity transform, 1 iteration (should be close to original)
        #[rustfmt::skip]
        let identity = [
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ];
        let node = crate::types::SdfNode::sphere(1.0).ifs(vec![identity], 1);
        assert_roundtrip(&node, 1e-5);
    }

    #[test]
    fn test_compile_noise() {
        let node = SdfNode::sphere(1.0).noise(0.1, 2.0, 42);
        let compiled = CompiledSdf::compile(&node);

        // noise, sphere, pop_transform, end
        assert_eq!(compiled.instruction_count(), 4);
        assert_eq!(compiled.instructions[0].opcode, OpCode::Noise);
        assert_eq!(compiled.instructions[0].params[0], 0.1); // amplitude
        assert_eq!(compiled.instructions[0].params[1], 2.0); // frequency
        assert_eq!(compiled.instructions[0].params[2], 42.0); // seed
        assert_eq!(compiled.instructions[1].opcode, OpCode::Sphere);
        assert_eq!(compiled.instructions[2].opcode, OpCode::PopTransform);
        assert_eq!(compiled.instructions[3].opcode, OpCode::End);
    }
}
