//! Shape modifier methods for SdfNode
//!
//! Author: Moroya Sakamoto

use glam::{Vec2, Vec3};
use std::sync::Arc;

use super::SdfNode;

impl SdfNode {
    // === Modifier methods ===

    /// Twist around Y-axis
    #[must_use]
    #[inline]
    pub fn twist(self, strength: f32) -> Self {
        Self::Twist {
            child: Arc::new(self),
            strength,
        }
    }

    /// Bend around Y-axis
    #[must_use]
    #[inline]
    pub fn bend(self, curvature: f32) -> Self {
        Self::Bend {
            child: Arc::new(self),
            curvature,
        }
    }

    /// Cell repetition with optional mirroring (odd cells reflected), infinite
    /// (`count: None`) or `count` cells per axis centred on the origin; spacing 0
    /// leaves an axis unrepeated. Mirrored repetition of a child inside its cell
    /// is exact; see [`crate::modifiers::modifier_repeat_cells`].
    ///
    /// # Errors
    ///
    /// [`RepeatCellsError::Spacing`](crate::modifiers::RepeatCellsError::Spacing) for a
    /// negative or non-finite spacing component or an all-zero spacing,
    /// [`RepeatCellsError::Count`](crate::modifiers::RepeatCellsError::Count) for a zero cell count or
    /// one above [`MAX_CELL_COUNT`](crate::modifiers::MAX_CELL_COUNT).
    pub fn repeat_cells(
        self,
        spacing: Vec3,
        count: Option<[u32; 3]>,
        mirror: bool,
    ) -> Result<Self, crate::modifiers::RepeatCellsError> {
        crate::modifiers::validate_repeat_cells(spacing, count)?;
        Ok(Self::RepeatCells {
            child: Arc::new(self),
            spacing,
            count,
            mirror,
            neighbours: crate::modifiers::CellNeighbours::OFF,
            variation: None,
        })
    }

    /// Check a `RepeatCells` node's parameters (any other node is `Ok`).
    ///
    /// # Errors
    ///
    /// As [`Self::repeat_cells`] (a literal node can carry any spacing and count).
    pub fn validate_repeat_cells(&self) -> Result<(), crate::modifiers::RepeatCellsError> {
        match self {
            Self::RepeatCells { spacing, count, .. } => {
                crate::modifiers::validate_repeat_cells(*spacing, *count)
            }
            _ => Ok(()),
        }
    }

    /// Infinite repetition
    #[must_use]
    #[inline]
    pub fn repeat_infinite(self, spacing_x: f32, spacing_y: f32, spacing_z: f32) -> Self {
        Self::RepeatInfinite {
            child: Arc::new(self),
            spacing: Vec3::new(spacing_x, spacing_y, spacing_z),
        }
    }

    /// Finite repetition
    #[must_use]
    #[inline]
    pub fn repeat_finite(self, count: [u32; 3], spacing: Vec3) -> Self {
        Self::RepeatFinite {
            child: Arc::new(self),
            count,
            spacing,
        }
    }

    /// Perlin noise displacement
    #[must_use]
    #[inline]
    pub fn noise(self, amplitude: f32, frequency: f32, seed: u32) -> Self {
        Self::Noise {
            child: Arc::new(self),
            amplitude,
            frequency,
            seed,
        }
    }

    /// Round edges
    #[must_use]
    #[inline]
    pub fn round(self, radius: f32) -> Self {
        Self::Round {
            child: Arc::new(self),
            radius,
        }
    }

    /// Create a shell (onion)
    #[must_use]
    #[inline]
    pub fn onion(self, thickness: f32) -> Self {
        Self::Onion {
            child: Arc::new(self),
            thickness,
        }
    }

    /// Elongate along an axis
    #[must_use]
    #[inline]
    pub fn elongate(self, x: f32, y: f32, z: f32) -> Self {
        Self::Elongate {
            child: Arc::new(self),
            amount: Vec3::new(x, y, z),
        }
    }

    /// Mirror along specified axes
    #[must_use]
    #[inline]
    pub fn mirror(self, x: bool, y: bool, z: bool) -> Self {
        Self::Mirror {
            child: Arc::new(self),
            axes: Vec3::new(
                if x { 1.0 } else { 0.0 },
                if y { 1.0 } else { 0.0 },
                if z { 1.0 } else { 0.0 },
            ),
        }
    }

    /// Revolution around Y-axis
    #[must_use]
    #[inline]
    pub fn revolution(self, offset: f32) -> Self {
        Self::Revolution {
            child: Arc::new(self),
            offset,
        }
    }

    /// Extrude along Z-axis
    #[must_use]
    #[inline]
    pub fn extrude(self, height: f32) -> Self {
        Self::Extrude {
            child: Arc::new(self),
            half_height: height * 0.5,
        }
    }

    /// Sweep along a quadratic Bezier curve in the XZ plane.
    /// Control points are (x, z) coordinates.
    #[must_use]
    #[inline]
    pub fn sweep_bezier(self, p0: Vec2, p1: Vec2, p2: Vec2) -> Self {
        Self::SweepBezier {
            child: Arc::new(self),
            p0,
            p1,
            p2,
        }
    }

    /// Taper along Y-axis: the child is evaluated at
    /// `(x, y, z) / (1 − y·factor)`, narrower at +Y for `factor > 0`.
    ///
    /// The child's reach (`[r_xz, r_y]` from its AABB) is computed here and
    /// stored in the node; it lets the evaluators bound the parent-space
    /// shape by a cone so that the singular plane `y = 1/factor` is not a
    /// phantom surface (see `real::taper_bound`). Rebuild the node with this
    /// constructor after changing the child.
    #[must_use]
    #[inline]
    pub fn taper(self, factor: f32) -> Self {
        let reach = crate::interval::taper_reach(&self);
        Self::Taper {
            child: Arc::new(self),
            factor,
            reach,
        }
    }

    /// Sin-based displacement
    #[must_use]
    #[inline]
    pub fn displacement(self, strength: f32) -> Self {
        Self::Displacement {
            child: Arc::new(self),
            strength,
        }
    }

    /// Sin-based displacement with custom amplitude + isotropic frequency
    /// (= e.g. frequency 15-30 for fine scale-like patterns、 Vec3::splat 化)
    #[must_use]
    #[inline]
    pub fn sine_displacement(self, amplitude: f32, frequency: f32) -> Self {
        Self::SineDisplacement {
            child: Arc::new(self),
            amplitude,
            frequency: glam::Vec3::splat(frequency),
        }
    }

    /// Sin-based displacement with anisotropic per-axis frequency
    /// (= e.g. `Vec3::new(10.0, 40.0, 10.0)` で軸別周波数、 細長菱形鱗用)
    #[must_use]
    #[inline]
    pub fn sine_displacement_aniso(self, amplitude: f32, frequency: glam::Vec3) -> Self {
        Self::SineDisplacement {
            child: Arc::new(self),
            amplitude,
            frequency,
        }
    }

    /// Polar repetition around Y-axis
    #[must_use]
    #[inline]
    pub fn polar_repeat(self, count: u32) -> Self {
        Self::PolarRepeat {
            child: Arc::new(self),
            count,
        }
    }

    /// Octant mirror (48-fold symmetry)
    #[must_use]
    #[inline]
    pub fn octant_mirror(self) -> Self {
        Self::OctantMirror {
            child: Arc::new(self),
        }
    }

    /// Apply shear deformation
    #[must_use]
    #[inline]
    pub fn shear(self, xy: f32, xz: f32, yz: f32) -> Self {
        Self::Shear {
            child: Arc::new(self),
            shear: Vec3::new(xy, xz, yz),
        }
    }

    /// Apply time-based animation
    #[must_use]
    #[inline]
    pub fn animated(self, speed: f32, amplitude: f32) -> Self {
        Self::Animated {
            child: Arc::new(self),
            speed,
            amplitude,
        }
    }

    /// Assign a material ID to this subtree
    #[must_use]
    #[inline]
    pub fn with_material(self, material_id: u32) -> Self {
        Self::WithMaterial {
            child: Arc::new(self),
            material_id,
        }
    }

    /// Icosahedral symmetry (120-fold)
    #[must_use]
    #[inline]
    pub fn icosahedral_symmetry(self) -> Self {
        Self::IcosahedralSymmetry {
            child: Arc::new(self),
        }
    }

    /// Iterated Function System
    #[must_use]
    #[inline]
    pub fn ifs(self, transforms: Vec<[f32; 16]>, iterations: u32) -> Self {
        Self::IFS {
            child: Arc::new(self),
            transforms,
            iterations,
        }
    }

    /// Heightmap displacement
    #[must_use]
    #[inline]
    pub fn heightmap_displacement(
        self,
        heightmap: Vec<f32>,
        width: u32,
        height: u32,
        amplitude: f32,
        scale: f32,
    ) -> Self {
        Self::HeightmapDisplacement {
            child: Arc::new(self),
            heightmap,
            width,
            height,
            amplitude,
            scale,
        }
    }

    /// Surface roughness (FBM noise)
    #[must_use]
    #[inline]
    pub fn surface_roughness(self, frequency: f32, amplitude: f32, octaves: u32) -> Self {
        Self::SurfaceRoughness {
            child: Arc::new(self),
            frequency,
            amplitude,
            octaves,
        }
    }

    /// Turns about Y up to an angle over a length, and stays there
    ///
    /// # Errors
    ///
    /// [`crate::modifiers::TwistStopError`] when a parameter is out of range
    pub fn twist_stop(
        self,
        stop: crate::modifiers::TwistStop,
    ) -> Result<Self, crate::modifiers::TwistStopError> {
        Ok(Self::TwistStop {
            child: Arc::new(self),
            stop: crate::modifiers::TwistStopLaw::new(stop)?,
        })
    }

    /// Turns about an upright axis, or nods about a level one, by an amount that comes in between two heights
    ///
    /// # Errors
    ///
    /// [`crate::modifiers::RotationByHeightError`] when a number is out of range, no box is known that holds
    /// the child, or the nod would fold it over itself
    pub fn rotation_by_height(
        self,
        law: crate::modifiers::RotationByHeight,
    ) -> Result<Self, crate::modifiers::RotationByHeightError> {
        let law = crate::modifiers::RotationByHeightLaw::of(&self, law)?;
        Ok(Self::RotationByHeight {
            child: Arc::new(self),
            law,
        })
    }
}
