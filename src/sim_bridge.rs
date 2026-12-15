//! Simulation Bridge: ALICE-SDF ↔ Simulation Modifiers
//!
//! Connects ALICE-SDF's `CompiledSdf` with ALICE-Physics simulation
//! modifiers (thermal, pressure, erosion, fracture, phase change).
//!
//! # Architecture
//!
//! ```text
//! CompiledSdf ──→ CompiledSdfField ──→ ModifiedSdf
//!                  (physics_bridge)      ├── ThermalModifier
//!                                        ├── PressureModifier
//!                                        ├── ErosionModifier
//!                                        ├── FractureModifier
//!                                        └── PhaseChangeModifier
//! ```
//!
//! The `SimulatedSdf` wrapper provides a convenient API for
//! combining an ALICE-SDF shape with physics simulation modifiers.
//!
//! # Example
//!
//! ```ignore
//! use alice_sdf::prelude::*;
//! use alice_sdf::sim_bridge::SimulatedSdf;
//! use alice_physics::thermal::{ThermalModifier, ThermalConfig};
//!
//! // Create SDF shape
//! let node = SdfNode::sphere(1.0);
//! let compiled = CompiledSdf::compile(&node);
//!
//! // Wrap with simulation (bounds auto-estimated or user-provided)
//! let mut sim = SimulatedSdf::new(compiled)?;
//! sim.add_thermal(ThermalConfig::default(), 16);
//!
//! // Query modified distance
//! let d = sim.distance(1.0, 0.0, 0.0);
//! ```
//!
//! Author: Moroya Sakamoto

use crate::compiled::CompiledSdf;
use crate::physics_bridge::CompiledSdfField;
use alice_physics::sdf_collider::SdfField;
use alice_physics::sdf_collider::WalledFieldRefusal;
use alice_physics::sim_modifier::{ModifiedSdf, PhysicsModifier};
use std::sync::Arc;

/// Default simulation bounds (half-extent)
const DEFAULT_HALF_EXTENT: f32 = 5.0;

// ============================================================================
// SimulatedSdf
// ============================================================================

/// SDF with physics simulation modifiers attached.
///
/// Wraps a `CompiledSdf` and chains physics modifiers that modify
/// the distance field based on simulation state (heat, pressure, etc.).
pub struct SimulatedSdf {
    /// The underlying modified SDF (CompiledSdf + modifiers)
    inner: ModifiedSdf,
    /// Reference to the compiled SDF (for re-use)
    compiled: Arc<CompiledSdf>,
    /// Simulation bounds (min corner)
    bounds_min: (f32, f32, f32),
    /// Simulation bounds (max corner)
    bounds_max: (f32, f32, f32),
}

impl SimulatedSdf {
    /// Create a new simulated SDF from a compiled SDF.
    ///
    /// Uses default bounds (-5..5). For accurate bounds, use `with_bounds`.
    ///
    /// # Errors
    ///
    /// The refusal of [`ModifiedSdf::new`]: a field that declares walls.
    pub fn new(compiled: CompiledSdf) -> Result<Self, WalledFieldRefusal> {
        Self::from_arc(Arc::new(compiled))
    }

    /// Create from an existing `Arc<CompiledSdf>`.
    ///
    /// # Errors
    ///
    /// The refusal of [`ModifiedSdf::new`]: a field that declares walls.
    pub fn from_arc(arc: Arc<CompiledSdf>) -> Result<Self, WalledFieldRefusal> {
        let field = CompiledSdfField::from_arc(Arc::clone(&arc));
        let modified = ModifiedSdf::new(Box::new(field))?;
        let e = DEFAULT_HALF_EXTENT;
        Ok(Self {
            inner: modified,
            compiled: arc,
            bounds_min: (-e, -e, -e),
            bounds_max: (e, e, e),
        })
    }

    /// Set custom simulation bounds.
    pub const fn with_bounds(mut self, min: (f32, f32, f32), max: (f32, f32, f32)) -> Self {
        self.bounds_min = min;
        self.bounds_max = max;
        self
    }

    /// Get the underlying compiled SDF.
    pub fn compiled(&self) -> &CompiledSdf {
        &self.compiled
    }

    /// Get simulation bounds.
    pub const fn bounds(&self) -> ((f32, f32, f32), (f32, f32, f32)) {
        (self.bounds_min, self.bounds_max)
    }

    /// Add a generic physics modifier.
    pub fn add_modifier(&mut self, modifier: Box<dyn PhysicsModifier>) {
        self.inner.add_modifier(modifier);
    }

    /// Number of active modifiers.
    pub fn modifier_count(&self) -> usize {
        self.inner.modifier_count()
    }

    /// Remove all modifiers.
    pub fn clear_modifiers(&mut self) {
        self.inner.clear_modifiers();
    }

    /// Update all modifier simulations by dt seconds.
    pub fn update(&mut self, dt: f32) {
        self.inner.update(dt);
    }

    /// Evaluate the simulated distance at a point.
    pub fn distance(&self, x: f32, y: f32, z: f32) -> f32 {
        self.inner.distance(x, y, z)
    }

    /// Evaluate the simulated normal at a point.
    pub fn normal(&self, x: f32, y: f32, z: f32) -> (f32, f32, f32) {
        self.inner.normal(x, y, z)
    }

    /// Get mutable access to a modifier by index.
    pub fn modifier_mut(&mut self, index: usize) -> Option<&mut dyn PhysicsModifier> {
        self.inner.modifier_mut(index)
    }

    // ========================================================================
    // Convenience methods for common modifiers
    // ========================================================================

    /// Add a thermal modifier with given config and field resolution.
    ///
    /// Returns the modifier index for later access.
    pub fn add_thermal(
        &mut self,
        config: alice_physics::thermal::ThermalConfig,
        resolution: usize,
    ) -> usize {
        let modifier = alice_physics::thermal::ThermalModifier::new(
            config,
            resolution,
            self.bounds_min,
            self.bounds_max,
        );
        let idx = self.modifier_count();
        self.add_modifier(Box::new(modifier));
        idx
    }

    /// Add a pressure modifier.
    pub fn add_pressure(
        &mut self,
        config: alice_physics::pressure::PressureConfig,
        resolution: usize,
    ) -> usize {
        let modifier = alice_physics::pressure::PressureModifier::new(
            config,
            resolution,
            self.bounds_min,
            self.bounds_max,
        );
        let idx = self.modifier_count();
        self.add_modifier(Box::new(modifier));
        idx
    }

    /// Add an erosion modifier.
    pub fn add_erosion(
        &mut self,
        config: alice_physics::erosion::ErosionConfig,
        resolution: usize,
    ) -> usize {
        let modifier = alice_physics::erosion::ErosionModifier::new(
            config,
            resolution,
            self.bounds_min,
            self.bounds_max,
        );
        let idx = self.modifier_count();
        self.add_modifier(Box::new(modifier));
        idx
    }

    /// Add a fracture modifier.
    pub fn add_fracture(
        &mut self,
        config: alice_physics::fracture::FractureConfig,
        resolution: usize,
    ) -> usize {
        let modifier = alice_physics::fracture::FractureModifier::new(
            config,
            resolution,
            self.bounds_min,
            self.bounds_max,
        );
        let idx = self.modifier_count();
        self.add_modifier(Box::new(modifier));
        idx
    }

    /// Add a phase change modifier.
    pub fn add_phase_change(
        &mut self,
        config: alice_physics::phase_change::PhaseChangeConfig,
        resolution: usize,
    ) -> usize {
        let modifier = alice_physics::phase_change::PhaseChangeModifier::new(
            config,
            resolution,
            self.bounds_min,
            self.bounds_max,
        );
        let idx = self.modifier_count();
        self.add_modifier(Box::new(modifier));
        idx
    }
}

/// Convenience function: create a simulated SDF from an SDF node.
///
/// # Errors
///
/// The refusal of [`SimulatedSdf::new`].
pub fn simulate_sdf(node: &crate::types::SdfNode) -> Result<SimulatedSdf, WalledFieldRefusal> {
    let compiled = CompiledSdf::compile(node);
    SimulatedSdf::new(compiled)
}

// ============================================================================
// GPU Mesh + Physics Pipeline
// ============================================================================

/// Why [`gpu_mesh_with_physics`] returned no bundle.
#[cfg(feature = "gpu")]
#[derive(Debug, thiserror::Error)]
pub enum GpuPhysicsError {
    /// The GPU marching cubes failed
    #[error(transparent)]
    Gpu(#[from] crate::compiled::GpuError),
    /// The physics field refused the compiled SDF ([`SimulatedSdf::new`])
    #[error("{0}")]
    Walled(WalledFieldRefusal),
}

/// GPU メッシュ生成と物理パイプラインの統合結果。
#[cfg(feature = "gpu")]
pub struct GpuPhysicsBundle {
    /// GPU MC で生成されたビジュアルメッシュ。
    pub mesh: crate::mesh::Mesh,
    /// 物理シミュレーション用 SDF。
    pub sim: SimulatedSdf,
}

/// GPU Marching Cubes でメッシュを生成し、同時に物理パイプラインを構築する。
///
/// ワンコールで:
/// 1. `SdfNode` → `CompiledSdf` にコンパイル
/// 2. GPU MC でビジュアルメッシュを生成
/// 3. `SimulatedSdf` を構築（物理モディファイア追加可能な状態）
///
/// # Arguments
/// * `node` - メッシュ化する SDF ノード
/// * `bounds_min` - ワールド空間の最小バウンド
/// * `bounds_max` - ワールド空間の最大バウンド
/// * `mc_config` - GPU MC 設定
///
/// # Errors
/// GPU MC が失敗した場合 ([`GpuPhysicsError::Gpu`]) と、物理側が SDF を拒んだ場合
/// ([`GpuPhysicsError::Walled`]) にエラーを返す。
#[cfg(feature = "gpu")]
pub fn gpu_mesh_with_physics(
    node: &crate::types::SdfNode,
    bounds_min: glam::Vec3,
    bounds_max: glam::Vec3,
    mc_config: &crate::mesh::gpu_marching_cubes::GpuMarchingCubesConfig,
) -> Result<GpuPhysicsBundle, GpuPhysicsError> {
    use crate::mesh::gpu_marching_cubes::gpu_marching_cubes;

    // GPU MC でメッシュ生成
    let mesh = gpu_marching_cubes(node, bounds_min, bounds_max, mc_config)?;

    // 物理用 CompiledSdf + SimulatedSdf を構築
    let compiled = CompiledSdf::compile(node);
    let sim = SimulatedSdf::new(compiled)
        .map_err(GpuPhysicsError::Walled)?
        .with_bounds(
            (bounds_min.x, bounds_min.y, bounds_min.z),
            (bounds_max.x, bounds_max.y, bounds_max.z),
        );

    Ok(GpuPhysicsBundle { mesh, sim })
}

/// 既存メッシュから物理パイプラインを構築する。
///
/// GPU MC 等で生成済みのメッシュに対して、
/// 元の SDF ノードから `SimulatedSdf` を後付けで構築する。
///
/// # Errors
///
/// The refusal of [`SimulatedSdf::new`].
pub fn attach_physics(
    node: &crate::types::SdfNode,
    bounds_min: (f32, f32, f32),
    bounds_max: (f32, f32, f32),
) -> Result<SimulatedSdf, WalledFieldRefusal> {
    let compiled = CompiledSdf::compile(node);
    Ok(SimulatedSdf::new(compiled)?.with_bounds(bounds_min, bounds_max))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::SdfNode;
    use alice_physics::pressure::PressureConfig;
    use alice_physics::thermal::ThermalConfig;

    #[test]
    fn test_simulated_sdf_no_modifiers() {
        let node = SdfNode::sphere(1.0);
        let sim = simulate_sdf(&node).expect("a compiled SDF field declares no walls");

        let d = sim.distance(2.0, 0.0, 0.0);
        assert!((d - 1.0).abs() < 0.01, "No modifiers: d={}", d);
    }

    #[test]
    fn test_simulated_sdf_with_thermal() {
        let node = SdfNode::sphere(1.0);
        let mut sim = simulate_sdf(&node).expect("a compiled SDF field declares no walls");

        let _idx = sim.add_thermal(ThermalConfig::default(), 8);
        assert_eq!(sim.modifier_count(), 1);

        // Without heat, distance unchanged
        let d = sim.distance(2.0, 0.0, 0.0);
        assert!((d - 1.0).abs() < 0.1, "No heat: d={}", d);
    }

    #[test]
    fn test_simulated_sdf_with_pressure() {
        let node = SdfNode::sphere(1.0);
        let mut sim = simulate_sdf(&node).expect("a compiled SDF field declares no walls");

        sim.add_pressure(PressureConfig::default(), 8);
        assert_eq!(sim.modifier_count(), 1);

        // Step simulation
        sim.update(0.016);

        let d = sim.distance(2.0, 0.0, 0.0);
        assert!((d - 1.0).abs() < 0.1, "No pressure: d={}", d);
    }

    #[test]
    fn test_simulated_sdf_multiple_modifiers() {
        let node = SdfNode::sphere(1.0);
        let mut sim = simulate_sdf(&node).expect("a compiled SDF field declares no walls");

        sim.add_thermal(ThermalConfig::default(), 8);
        sim.add_pressure(PressureConfig::default(), 8);
        assert_eq!(sim.modifier_count(), 2);

        // Step several times
        for _ in 0..10 {
            sim.update(0.016);
        }

        // Distance should still be reasonable
        let d = sim.distance(2.0, 0.0, 0.0);
        assert!(d > 0.0, "Should still be outside: d={}", d);
    }

    #[test]
    fn test_attach_physics() {
        let node = SdfNode::sphere(1.0);
        let sim = attach_physics(&node, (-3.0, -3.0, -3.0), (3.0, 3.0, 3.0))
            .expect("a compiled SDF field declares no walls");

        let (bmin, bmax) = sim.bounds();
        assert_eq!(bmin, (-3.0, -3.0, -3.0));
        assert_eq!(bmax, (3.0, 3.0, 3.0));

        // 距離評価が正常に動作すること
        let d = sim.distance(2.0, 0.0, 0.0);
        assert!((d - 1.0).abs() < 0.01, "attach_physics d={}", d);
    }

    #[test]
    fn test_attach_physics_with_modifiers() {
        let node = SdfNode::sphere(1.0);
        let mut sim = attach_physics(&node, (-2.0, -2.0, -2.0), (2.0, 2.0, 2.0))
            .expect("a compiled SDF field declares no walls");

        sim.add_thermal(ThermalConfig::default(), 8);
        assert_eq!(sim.modifier_count(), 1);

        sim.update(0.016);
        let d = sim.distance(2.0, 0.0, 0.0);
        assert!(d > 0.0, "Should still be outside: d={}", d);
    }

    #[test]
    fn test_simulated_sdf_custom_bounds() {
        let node = SdfNode::sphere(1.0);
        let sim = SimulatedSdf::new(CompiledSdf::compile(&node))
            .expect("a compiled SDF field declares no walls")
            .with_bounds((-2.0, -2.0, -2.0), (2.0, 2.0, 2.0));

        let (bmin, bmax) = sim.bounds();
        assert_eq!(bmin, (-2.0, -2.0, -2.0));
        assert_eq!(bmax, (2.0, 2.0, 2.0));
    }
}
