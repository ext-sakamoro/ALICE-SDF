//! Iterative `Drop` for [`SdfNode`]
//!
//! `SdfNode` は子を `Arc<Self>` で持つ再帰 enum なので、default の drop は
//! 子 → 孫 → … と再帰し、深さに比例して native stack を消費する
//! LOL stdlib の product tree は `subtract` を 2,400 段 nest する (正当な
//! 形) ため、2 MB stack の thread では drop だけで overflow していた
//!
//! ここでは子を heap 上の明示 stack に移してから解放する 再帰は一切ない
//!
//! 共有 subtree (`Arc::clone` で複数の親から参照される node) は
//! `Arc::try_unwrap` が `Err` を返すのでそのまま手放す 最後の所有者が
//! drop する時に同じ routine が走るので、深さに依らず stack 消費は O(1)
//!
//! Author: Moroya Sakamoto

use super::SdfNode;
use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock};

/// 子 field を抜き取った跡に置く leaf `Arc` は refcount の増減だけで
/// allocation を伴わないので、drop の総 cost は node 数に線形
fn leaf_sentinel() -> Arc<SdfNode> {
    static LEAF: OnceLock<Arc<SdfNode>> = OnceLock::new();
    Arc::clone(LEAF.get_or_init(|| Arc::new(SdfNode::Sphere { radius: 0.0 })))
}

/// Call `$visit` on each child slot of `$node`, in field order. `$node` is `&SdfNode` or
/// `&mut SdfNode`, and the slots are `&Arc<SdfNode>` or `&mut Arc<SdfNode>` to match. The one
/// list of child fields: the iterative drop ([`SdfNode::take_children_into`]), the child
/// iterator ([`SdfNode::children`]) and the depth ([`SdfNode::nesting_depth`]) all walk it, so
/// they cannot disagree. A variant with a child field added to the enum must be added here
/// (the match has no catch-all; `tests/sdf_node_children.rs` checks the fields against the
/// enum's source).
macro_rules! for_each_child {
    ($node:expr, $visit:expr) => {{
        #[allow(unused_mut)]
        let mut visit = $visit;
        match $node {
            // 二項 operation (24)
            Self::Union { a, b, .. }
            | Self::Intersection { a, b, .. }
            | Self::Subtraction { a, b, .. }
            | Self::SmoothUnion { a, b, .. }
            | Self::SmoothIntersection { a, b, .. }
            | Self::SmoothSubtraction { a, b, .. }
            | Self::ChamferUnion { a, b, .. }
            | Self::ChamferIntersection { a, b, .. }
            | Self::ChamferSubtraction { a, b, .. }
            | Self::StairsUnion { a, b, .. }
            | Self::StairsIntersection { a, b, .. }
            | Self::StairsSubtraction { a, b, .. }
            | Self::ColumnsUnion { a, b, .. }
            | Self::ColumnsIntersection { a, b, .. }
            | Self::ColumnsSubtraction { a, b, .. }
            | Self::ExpSmoothUnion { a, b, .. }
            | Self::ExpSmoothIntersection { a, b, .. }
            | Self::ExpSmoothSubtraction { a, b, .. }
            | Self::SmoothBlend { a, b, .. }
            | Self::JoinAround { a, b, .. }
            | Self::XOR { a, b, .. }
            | Self::Pipe { a, b, .. }
            | Self::Engrave { a, b, .. }
            | Self::Groove { a, b, .. }
            | Self::Tongue { a, b, .. }
            | Self::Morph { a, b, .. } => {
                visit(a);
                visit(b);
            }
            Self::MetricBlend { inner, outer, .. } => {
                visit(inner);
                visit(outer);
            }
            Self::BranchJoin {
                trunk, left, right, ..
            } => {
                visit(trunk);
                visit(left);
                visit(right);
            }

            // 単項 transform (7) + modifier (23) + Animated
            Self::Translate { child, .. }
            | Self::Rotate { child, .. }
            | Self::Scale { child, .. }
            | Self::ScaleNonUniform { child, .. }
            | Self::Shear { child, .. }
            | Self::ProjectiveTransform { child, .. }
            | Self::SdfSkinning { child, .. }
            | Self::GridWarp { child, .. }
            | Self::BellPull { child, .. }
            | Self::Round { child, .. }
            | Self::Onion { child, .. }
            | Self::Elongate { child, .. }
            | Self::Twist { child, .. }
            | Self::TwistStop { child, .. }
            | Self::RotationByHeight { child, .. }
            | Self::AddByPlace { child, .. }
            | Self::Bend { child, .. }
            | Self::Taper { child, .. }
            | Self::Mirror { child, .. }
            | Self::OctantMirror { child, .. }
            | Self::IcosahedralSymmetry { child, .. }
            | Self::RepeatInfinite { child, .. }
            | Self::RepeatFinite { child, .. }
            | Self::RepeatCells { child, .. }
            | Self::PolarRepeat { child, .. }
            | Self::Displacement { child, .. }
            | Self::SineDisplacement { child, .. }
            | Self::HeightmapDisplacement { child, .. }
            | Self::Noise { child, .. }
            | Self::SurfaceRoughness { child, .. }
            | Self::Revolution { child, .. }
            | Self::Extrude { child, .. }
            | Self::SweepBezier { child, .. }
            | Self::LatticeDeform { child, .. }
            | Self::IFS { child, .. }
            | Self::WithMaterial { child, .. }
            | Self::Pose { child }
            | Self::Animated { child, .. } => {
                visit(child);
            }

            // 葉は子を持たない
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
            | Self::RoundedRect2D { .. }
            | Self::Annular2D { .. }
            | Self::Terrain { .. }
            | Self::Loft { .. }
            | Self::LoftCurves { .. }
            | Self::SectionStack { .. }
            | Self::SmoothSectionStack { .. }
            | Self::ProfiledBar(..)
            | Self::BentSectionStack(..) => {}
        }
    }};
}
impl SdfNode {
    /// 子 `Arc` を全て `out` に移し、自身は leaf 相当の状態にする
    ///
    /// 子を持たない variant では何もしない 子を持つ variant を追加した時は
    /// ここにも arm を足す (`tests` の `take_children_covers_every_family`
    /// が代表 variant で検知する)
    pub(crate) fn take_children_into(&mut self, out: &mut Vec<Arc<Self>>) {
        for_each_child!(self, |slot: &mut Arc<Self>| out
            .push(std::mem::replace(slot, leaf_sentinel())));
    }

    /// The direct children of this node, in field order (`a` before `b`, `inner` before
    /// `outer`); none for a leaf. It walks the same list of child fields as the drop.
    pub fn children<'a>(&'a self) -> impl Iterator<Item = &'a Self> {
        let mut out: Vec<&'a Self> = Vec::with_capacity(2);
        for_each_child!(self, |c: &'a Arc<Self>| out.push(&**c));
        out.into_iter()
    }

    /// The number of nodes on the longest path from this node down to a leaf (a leaf is 1).
    /// Counted with an explicit stack, so the native stack does not grow with the depth; a
    /// subtree shared by several parents is walked again only when it is reached deeper.
    pub fn nesting_depth(&self) -> usize {
        let mut deepest = 0;
        let mut reached: BTreeMap<*const Self, usize> = BTreeMap::new();
        let mut stack: Vec<(&Self, usize)> = vec![(self, 1)];
        while let Some((node, depth)) = stack.pop() {
            deepest = deepest.max(depth);
            for child in node.children() {
                let at: *const Self = child;
                if reached.get(&at).is_none_or(|&seen| seen < depth + 1) {
                    reached.insert(at, depth + 1);
                    stack.push((child, depth + 1));
                }
            }
        }
        deepest
    }
}

impl Drop for SdfNode {
    fn drop(&mut self) {
        let mut stack: Vec<Arc<Self>> = Vec::new();
        self.take_children_into(&mut stack);
        if stack.is_empty() {
            return;
        }
        while let Some(child) = stack.pop() {
            // 唯一の所有者なら中身を取り出して、その子を先に stack へ退避する
            // `node` はここで scope を抜けて drop されるが、子は既に空なので
            // 再帰は 1 段で止まる 共有中 (`Err`) なら refcount -1 のみ
            if let Ok(mut node) = Arc::try_unwrap(child) {
                node.take_children_into(&mut stack);
            }
        }
    }
}
