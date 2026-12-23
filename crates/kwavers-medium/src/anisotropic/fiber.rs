//! Muscle fiber modeling for anisotropic biological tissues
//!
//! References:
//! - Blemker et al. (2005). "A 3D model of muscle reveals the causes of nonuniform strains"

use kwavers_core::constants::numerical::TWO_PI;
use leto::Array3;
use std::f64::consts::PI;

/// Fiber orientation in 3D space
#[derive(Debug, Clone, Default)]
pub struct FiberOrientation {
    /// Azimuthal angle (φ) in radians
    pub azimuth: f64,
    /// Polar angle (θ) in radians
    pub elevation: f64,
}

impl FiberOrientation {
    /// Create from angles
    #[must_use]
    pub fn from_angles(azimuth: f64, elevation: f64) -> Self {
        Self { azimuth, elevation }
    }

    /// Convert to unit vector
    #[must_use]
    pub fn to_vector(&self) -> [f64; 3] {
        let (sin_theta, cos_theta) = self.elevation.sin_cos();
        let (sin_phi, cos_phi) = self.azimuth.sin_cos();

        [sin_theta * cos_phi, sin_theta * sin_phi, cos_theta]
    }

    /// Create from vector
    #[must_use]
    pub fn from_vector(v: &[f64; 3]) -> Self {
        let r = v[2].mul_add(v[2], v[0].mul_add(v[0], v[1] * v[1])).sqrt();
        if r < 1e-10 {
            return Self {
                azimuth: 0.0,
                elevation: 0.0,
            };
        }

        let elevation = (v[2] / r).acos();
        let azimuth = v[1].atan2(v[0]);

        Self { azimuth, elevation }
    }
}

use kwavers_grid::Grid;
/// Muscle fiber model for anisotropic wave propagation
#[derive(Debug)]
pub struct MuscleFiberModel {
    /// Fiber orientations at each grid point
    fiber_field: Array3<FiberOrientation>,
    /// Pennation angle (angle between fibers and force direction)
    pennation_angle: f64,
    /// Fiber volume fraction
    volume_fraction: f64,
}

impl MuscleFiberModel {
    /// Create uniform fiber model
    pub fn uniform(grid: &Grid, orientation: FiberOrientation, pennation_angle: f64) -> Self {
        let fiber_field = Array3::from_elem([grid.nx, grid.ny, grid.nz], orientation);

        Self {
            fiber_field,
            pennation_angle,
            volume_fraction: 0.3, // Typical for muscle
        }
    }

    /// Create helical fiber arrangement (e.g., cardiac muscle) on a cylinder
    /// aligned with the z-axis.
    ///
    /// Fibers are tangent to the cylindrical surface (`e_θ = (-sin φ, cos φ, 0)`)
    /// with helix angle `α` varying linearly from `-60°` to `+60°` with normalized
    /// radius `r / radius`: `f = cos(α) e_θ + sin(α) ẑ`, independent of `z`.
    pub fn helical(grid: &Grid, _pitch: f64, radius: f64) -> Self {
        let mut fiber_field =
            Array3::from_elem([grid.nx, grid.ny, grid.nz], FiberOrientation::default());
        let inv_radius = if radius > 0.0 { 1.0 / radius } else { 0.0 };

        for i in 0..grid.nx {
            for j in 0..grid.ny {
                for k in 0..grid.nz {
                    let (x, y, _z) = grid.coords(i, j, k);

                    // Helical angle varies with normalized radius: -60° to +60°
                    let r = (x.hypot(y) * inv_radius).min(1.0);
                    let helix_angle = -PI / 3.0 + r * TWO_PI / 3.0;

                    // Circumferential tangent is φ + π/2; polar angle from +z is π/2 - α
                    let azimuth = y.atan2(x) + std::f64::consts::FRAC_PI_2;
                    let elevation = std::f64::consts::FRAC_PI_2 - helix_angle;

                    fiber_field[[i, j, k]] = FiberOrientation::from_angles(azimuth, elevation);
                }
            }
        }

        Self {
            fiber_field,
            pennation_angle: 0.0,
            volume_fraction: 0.3,
        }
    }

    /// Get fiber orientation at specific location
    #[must_use]
    pub fn orientation_at(&self, i: usize, j: usize, k: usize) -> &FiberOrientation {
        &self.fiber_field[[i, j, k]]
    }

    /// Calculate local stiffness enhancement along fiber direction
    #[must_use]
    pub fn stiffness_enhancement(&self, along_fiber: bool) -> f64 {
        if along_fiber {
            // Fibers are stiffer along their length
            2.0f64.mul_add(self.volume_fraction, 1.0)
        } else {
            // Softer perpendicular to fibers
            0.5f64.mul_add(-self.volume_fraction, 1.0)
        }
    }

    /// Apply pennation correction to wave speed
    #[must_use]
    pub fn pennation_correction(&self, wave_speed: f64) -> f64 {
        // Pennation reduces effective stiffness
        wave_speed * self.pennation_angle.cos()
    }

    /// Check if point is within fiber bundle
    #[must_use]
    pub fn is_fiber_region(&self, i: usize, j: usize, k: usize) -> bool {
        // Could implement more complex fiber bundle geometry
        i < self.fiber_field.shape()[0]
            && j < self.fiber_field.shape()[1]
            && k < self.fiber_field.shape()[2]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fiber_orientation_conversion() {
        let orientation = FiberOrientation::from_angles(0.0, PI / 2.0);
        let vector = orientation.to_vector();

        assert!((vector[0] - 1.0).abs() < 1e-10);
        assert!(vector[1].abs() < 1e-10);
        assert!(vector[2].abs() < 1e-10);
    }

    #[test]
    fn test_fiber_orientation_roundtrip() {
        let original = FiberOrientation::from_angles(PI / 4.0, PI / 3.0);
        let vector = original.to_vector();
        let recovered = FiberOrientation::from_vector(&vector);

        assert!((original.azimuth - recovered.azimuth).abs() < 1e-10);
        assert!((original.elevation - recovered.elevation).abs() < 1e-10);
    }
}
