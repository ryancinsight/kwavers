//! Core medium trait definitions for acoustic simulations
//!
//! This module provides fundamental traits that all medium types must implement,
//! establishing a Single Source of Truth (SSOT) for medium behaviors.
//!
//! ## Absorption storage convention (KW-MEDIUM-ABSORPTION-STORAGE-UNITS)
//!
//! The Szabo power-law prefactor α₀ in `dB/(MHz^y·cm)` lives only in
//! user-facing inputs (factory arguments, `absorption_fn` closures, HU-model
//! tables). Every stored absorption field and every accessor reports Np/m at
//! the medium's reference frequency: fills convert with
//! `× DB_TO_NP × 100` ([`kwavers_core::constants::DB_TO_NP`], Szabo 1994), the
//! typed [`CoreMedium::absorption`] point getter and the raw
//! [`ArrayAccess::absorption_array`] view agree with
//! `AcousticProperties::absorption_coefficient` evaluated at the reference
//! frequency, and frequency scaling stays in `absorption_coefficient(f)`.

use aequitas::systems::si::quantities::{
    Dimensionless, Frequency, MassDensity, ReciprocalLength, Velocity,
};
use eunomia::convert::IntegerTarget;
use kwavers_core::constants::REFERENCE_FREQUENCY_HZ;
use kwavers_core::error::KwaversResult;
use kwavers_core::ComponentBase;
use kwavers_grid::Grid;
use leto::{Array3, ArrayView3, ArrayViewMut3};

/// Minimum physical density to prevent numerical instabilities (kg/m³)
pub const MIN_PHYSICAL_DENSITY: f64 = 1.0;

/// Minimum physical sound speed to prevent numerical instabilities (m/s).
///
/// 100.0 m/s is the conservative lower bound: no real acoustic propagation medium
/// has a sound speed below this value (air ≈ 343 m/s, soft gels ≥ 100 m/s).
/// Values below this floor indicate degenerate or uninitialized medium data.
pub const MIN_PHYSICAL_SOUND_SPEED: f64 = 100.0;

/// Core trait that all medium types must implement
///
/// Provides the fundamental interface for accessing acoustic properties
/// in a spatially-varying medium. Extends [`kwavers_core::ComponentBase`]
/// so all implementations are `Debug + Send + Sync`.
pub trait CoreMedium: ComponentBase {
    /// Get sound speed at a specific grid point, in metres per second.
    ///
    /// The array-access fast paths (`sound_speed_array` etc.) stay raw
    /// `ArrayView3<f64>` — the per-cell hot path is dimension-agnostic.
    fn sound_speed(&self, i: usize, j: usize, k: usize) -> Velocity<f64>;

    /// Get density at a specific grid point, in kilograms per cubic metre.
    fn density(&self, i: usize, j: usize, k: usize) -> MassDensity<f64>;

    /// Get absorption coefficient at a specific grid point, in nepers per metre.
    fn absorption(&self, i: usize, j: usize, k: usize) -> ReciprocalLength<f64>;

    /// Absorbed share of total attenuation at a grid point, in `[0, 1]`.
    ///
    /// Propagation uses [`Self::absorption`]. Heat deposition uses this fraction
    /// times that attenuation. The default is `1`, the soft-tissue share.
    fn absorption_fraction(&self, _i: usize, _j: usize, _k: usize) -> f64 {
        1.0
    }

    /// Get nonlinearity parameter B/A at a specific grid point (dimensionless).
    fn nonlinearity(&self, i: usize, j: usize, k: usize) -> Dimensionless<f64>;

    /// Get maximum sound speed in the medium, in metres per second.
    fn max_sound_speed(&self) -> Velocity<f64>;

    /// Check if the medium is homogeneous
    fn is_homogeneous(&self) -> bool;

    /// Get reference frequency for the medium in hertz (used for absorption calculations)
    fn reference_frequency(&self) -> Frequency<f64> {
        Frequency::from_base(REFERENCE_FREQUENCY_HZ)
    }

    /// Validate medium properties against physical constraints
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    fn validate(&self, grid: &Grid) -> KwaversResult<()>;
}

/// Trait for array-based access to medium properties
///
/// Provides efficient batch access to medium properties through array views.
/// Implements zero-copy principles for performance optimization.
pub trait ArrayAccess: CoreMedium {
    /// Get sound speed as an array view
    fn sound_speed_array(&self) -> ArrayView3<'_, f64>;

    /// Get density as an array view
    fn density_array(&self) -> ArrayView3<'_, f64>;

    /// Get absorption as an array view, in nepers per metre at the medium's
    /// reference frequency (same values as [`CoreMedium::absorption`); see the
    /// module-level storage convention.
    fn absorption_array(&self) -> ArrayView3<'_, f64>;

    /// Get nonlinearity as an array view
    fn nonlinearity_array(&self) -> ArrayView3<'_, f64>;

    /// Get mutable sound speed array (for heterogeneous media)
    fn sound_speed_array_mut(&mut self) -> Option<ArrayViewMut3<'_, f64>> {
        None
    }

    /// Get mutable density array (for heterogeneous media)
    fn density_array_mut(&mut self) -> Option<ArrayViewMut3<'_, f64>> {
        None
    }

    /// Get mutable absorption array (for heterogeneous media)
    fn absorption_array_mut(&mut self) -> Option<ArrayViewMut3<'_, f64>> {
        None
    }

    /// Get mutable nonlinearity array (for heterogeneous media)
    fn nonlinearity_array_mut(&mut self) -> Option<ArrayViewMut3<'_, f64>> {
        None
    }
}

/// Calculate maximum sound speed from a 3D array
///
/// Efficiently finds the maximum value using iterator combinators
/// for potential SIMD optimization by the compiler.
#[must_use]
pub fn max_sound_speed(sound_speed: &Array3<f64>) -> f64 {
    sound_speed
        .iter()
        .fold(f64::NEG_INFINITY, |max, &val| max.max(val))
}

/// Calculate maximum sound speed with custom point-wise accessor
///
/// Provides flexibility for media that compute properties on-demand
/// rather than storing them in arrays.
pub fn max_sound_speed_pointwise<F>(nx: usize, ny: usize, nz: usize, accessor: F) -> f64
where
    F: Fn(usize, usize, usize) -> f64,
{
    let mut max_speed = f64::NEG_INFINITY;

    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                max_speed = max_speed.max(accessor(i, j, k));
            }
        }
    }

    max_speed
}

/// Convert continuous coordinates to discrete grid indices
///
/// # Arguments
/// * `x` - Continuous x coordinate
/// * `y` - Continuous y coordinate  
/// * `z` - Continuous z coordinate
/// * `grid` - Grid structure containing spacing and dimensions
///
/// # Returns
/// Tuple of (i, j, k) discrete indices
#[inline]
pub fn continuous_to_discrete(x: f64, y: f64, z: f64, grid: &Grid) -> (usize, usize, usize) {
    // Nearest-sample lookup with clamping: half ties round away from zero,
    // below-origin positions saturate to the first cell, past-the-end to the
    // last, and non-finite positions map to zero. `from_truncated` saturates
    // instead of wrapping, so no manual conversions are needed.
    let axis = |position: f64, origin: f64, spacing: f64, count: usize| {
        usize::from_truncated(((position - origin) / spacing).round().max(0.0))
            .min(count.saturating_sub(1))
    };
    let i = axis(x, grid.origin[0], grid.dx, grid.nx);
    let j = axis(y, grid.origin[1], grid.dy, grid.ny);
    let k = axis(z, grid.origin[2], grid.dz, grid.nz);
    (i, j, k)
}

#[cfg(test)]
mod tests {
    use super::*;
    use kwavers_core::constants::fundamental::SOUND_SPEED_WATER_SIM;

    #[test]
    fn test_max_sound_speed() {
        let mut data = Array3::zeros([2, 2, 2]);
        data[[0, 0, 0]] = SOUND_SPEED_WATER_SIM;
        data[[1, 1, 1]] = 1600.0;

        assert_eq!(max_sound_speed(&data), 1600.0);
    }

    #[test]
    fn test_max_sound_speed_pointwise() {
        let accessor = |i: usize, j: usize, k: usize| {
            if i == 1 && j == 1 && k == 1 {
                1600.0
            } else {
                SOUND_SPEED_WATER_SIM
            }
        };

        assert_eq!(max_sound_speed_pointwise(2, 2, 2, accessor), 1600.0);
    }

    #[test]
    fn test_continuous_to_discrete_is_origin_relative() {
        // Regression test for ryancinsight/kwavers#1649: positions measure
        // from the grid origin, not from zero.
        let mut grid = Grid::new(4, 5, 6, 0.2, 0.3, 0.4).unwrap();
        grid.origin = [1.0, -2.0, 0.5];

        assert_eq!(continuous_to_discrete(1.0, -2.0, 0.5, &grid), (0, 0, 0));
        assert_eq!(continuous_to_discrete(1.4, -1.1, 2.1, &grid), (2, 3, 4));
        // Below the origin clamps to the first cell rather than wrapping.
        assert_eq!(continuous_to_discrete(0.99, -2.0, 0.5, &grid), (0, 0, 0));
    }
}
