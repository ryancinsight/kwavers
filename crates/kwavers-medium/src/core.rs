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
use kwavers_math::fft::kspace_reference_speed;
use leto::{Array3, ArrayView3, ArrayViewMut3};

/// Minimum physical density to prevent numerical instabilities (kg/m³)
pub const MIN_PHYSICAL_DENSITY: f64 = 1.0;

/// Minimum physical sound speed to prevent numerical instabilities (m/s).
///
/// 100.0 m/s is the conservative lower bound: no real acoustic propagation medium
/// has a sound speed below this value (air ≈ 343 m/s, soft gels ≥ 100 m/s).
/// Values below this floor indicate degenerate or uninitialized medium data.
pub const MIN_PHYSICAL_SOUND_SPEED: f64 = 100.0;

/// Raise a finite positive sample to `floor`; pass a non-finite or
/// non-positive one through unchanged.
///
/// `NaN.max(floor)` is `floor`, so flooring every sample would turn a NaN or a
/// negative cell into a plausible material value. Passing it through leaves it
/// for the solvers' shared construction check
/// ([`MaterialFields::reference_speed`](crate::MaterialFields::reference_speed))
/// to refuse (#1865).
#[inline]
#[must_use]
pub(crate) fn floor_physical(value: f64, floor: f64) -> f64 {
    if value.is_finite() && value > 0.0 {
        value.max(floor)
    } else {
        value
    }
}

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
    ///
    /// The legacy infallible accessor reports NaN for invalid speed data.
    /// Stability-sensitive callers should use [`crate::reference_sound_speed`],
    /// which validates every speed sampled on the simulation grid.
    fn max_sound_speed(&self) -> Velocity<f64>;

    /// Check if the medium is homogeneous.
    ///
    /// Returning true promises that indexed properties can be sampled once
    /// and broadcast on the simulation grid.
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

/// Calculate the validated maximum sound speed from a 3D array.
///
/// # Errors
/// Returns an error for an empty field or a non-finite or non-positive cell.
pub fn try_max_sound_speed(sound_speed: &Array3<f64>) -> KwaversResult<f64> {
    kspace_reference_speed(sound_speed.iter().copied())
}

/// Calculate maximum sound speed from a 3D array.
///
/// Retains the infallible API; invalid data produces NaN. Use
/// [`try_max_sound_speed`] when the caller can propagate errors.
#[must_use]
pub fn max_sound_speed(sound_speed: &Array3<f64>) -> f64 {
    try_max_sound_speed(sound_speed).unwrap_or(f64::NAN)
}

/// Calculate the validated maximum speed from a custom pointwise accessor.
///
/// Visits the same full grid as material sampling, without allocating any
/// material array. This supports procedural media.
/// # Errors
/// Returns an error for an empty grid or a non-finite or non-positive cell.
pub fn try_max_sound_speed_pointwise<F>(
    nx: usize,
    ny: usize,
    nz: usize,
    accessor: F,
) -> KwaversResult<f64>
where
    F: Fn(usize, usize, usize) -> f64,
{
    if nx == 0 || ny == 0 || nz == 0 {
        return kspace_reference_speed(std::iter::empty::<f64>());
    }
    let accessor = &accessor;
    kspace_reference_speed(
        (0..nz).flat_map(|k| (0..ny).flat_map(move |j| (0..nx).map(move |i| accessor(i, j, k)))),
    )
}

/// Calculate maximum sound speed with a custom pointwise accessor.
///
/// Retains the infallible API; invalid data produces NaN. Use
/// [`try_max_sound_speed_pointwise`] when the caller can propagate errors.
pub fn max_sound_speed_pointwise<F>(nx: usize, ny: usize, nz: usize, accessor: F) -> f64
where
    F: Fn(usize, usize, usize) -> f64,
{
    try_max_sound_speed_pointwise(nx, ny, nz, accessor).unwrap_or(f64::NAN)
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
    let [fi, fj, fk] = grid.continuous_index([x, y, z]);
    let axis = |index: f64, count: usize| {
        usize::from_truncated(index.round().max(0.0)).min(count.saturating_sub(1))
    };
    let i = axis(fi, grid.nx);
    let j = axis(fj, grid.ny);
    let k = axis(fk, grid.nz);
    (i, j, k)
}

#[cfg(test)]
mod tests {
    use super::*;
    use kwavers_core::constants::fundamental::SOUND_SPEED_WATER_SIM;

    #[test]
    fn test_max_sound_speed() {
        let mut data = Array3::from_elem([2, 2, 2], SOUND_SPEED_WATER_SIM);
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
    fn reductions_reject_every_invalid_sample_and_empty_fields() {
        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -0.0, -1.0] {
            let mut data = Array3::from_elem([2, 2, 2], 1500.0);
            data[[1, 1, 1]] = invalid;
            let accessor = |i, j, k| data[[i, j, k]];
            assert!(try_max_sound_speed(&data).is_err());
            assert!(max_sound_speed(&data).is_nan());
            assert!(try_max_sound_speed_pointwise(2, 2, 2, accessor).is_err());
            assert!(max_sound_speed_pointwise(2, 2, 2, accessor).is_nan());
        }
        let empty = Array3::zeros([0, 2, 2]);
        assert!(try_max_sound_speed(&empty).is_err());
        assert!(max_sound_speed(&empty).is_nan());
        let unreachable = |_, _, _| panic!("empty grid must not access samples");
        assert!(try_max_sound_speed_pointwise(2, 0, 2, unreachable).is_err());
        assert!(max_sound_speed_pointwise(2, 0, 2, unreachable).is_nan());
    }

    // Measure in release mode, on the same process/runner; this reports
    // overhead rather than asserting a timing threshold on noisy CI hardware.
    #[test]
    #[ignore = "release-mode timing diagnostic"]
    fn validated_speed_reduction_release_timing() {
        use std::hint::black_box;
        use std::time::{Duration, Instant};

        use crate::heterogeneous::HeterogeneousMedium;
        use crate::{reference_sound_speed, HomogeneousMedium};

        for (n, repetitions) in [(32, 100), (128, 10)] {
            let grid = Grid::new(n, n, n, 1e-3, 1e-3, 1e-3).unwrap();
            let mut medium = HeterogeneousMedium::new(n, n, n, false);
            medium.sound_speed.fill(1500.0);
            medium.density.fill(1000.0);
            medium.sound_speed[[1, 1, 1]] = 3000.0;
            let uniform = HomogeneousMedium::new(1000.0, 1500.0, 0.0, 0.0, &grid);
            let field = &medium.sound_speed;
            let as_dyn: &dyn CoreMedium = &medium;
            let raw_max = || {
                black_box(field)
                    .iter()
                    .copied()
                    .fold(f64::NEG_INFINITY, f64::max)
            };
            let checked_max = || try_max_sound_speed(black_box(field)).unwrap();
            let sampled_max = || reference_sound_speed(black_box(as_dyn), &grid).unwrap();
            let uniform_max = || reference_sound_speed(black_box(&uniform), &grid).unwrap();
            assert_eq!(raw_max(), 3000.0);
            assert_eq!(checked_max(), 3000.0);
            assert_eq!(sampled_max(), 3000.0);
            assert_eq!(uniform_max(), 1500.0);

            let mut raw = Duration::ZERO;
            let mut validated = Duration::ZERO;
            let mut sampled = Duration::ZERO;
            let mut homogeneous = Duration::ZERO;
            // Alternate the order to reduce systematic cache warming bias.
            for repeat in 0..repetitions {
                let measure = |f: &dyn Fn() -> f64, expected| {
                    let start = Instant::now();
                    let value = black_box(f());
                    let elapsed = start.elapsed();
                    assert_eq!(value, expected);
                    elapsed
                };
                if repeat % 2 == 0 {
                    raw += measure(&raw_max, 3000.0);
                    validated += measure(&checked_max, 3000.0);
                    sampled += measure(&sampled_max, 3000.0);
                } else {
                    sampled += measure(&sampled_max, 3000.0);
                    validated += measure(&checked_max, 3000.0);
                    raw += measure(&raw_max, 3000.0);
                }
                homogeneous += measure(&uniform_max, 1500.0);
            }
            let samples = (n * n * n * repetitions) as f64;
            eprintln!(
                "speed reduction {n}^3, {repetitions} repeats: raw {:.3} ns/cell; validated array {:.3} ns/cell; sampled {:.3} ns/cell; homogeneous {:.1} ns/call",
                raw.as_secs_f64() * 1e9 / samples,
                validated.as_secs_f64() * 1e9 / samples,
                sampled.as_secs_f64() * 1e9 / samples,
                homogeneous.as_secs_f64() * 1e9 / repetitions as f64,
            );
        }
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
