//! Beamforming algorithms for phased array control
//!
//! This module provides a **hardware-focused wrapper** around canonical delay
//! calculation utilities. It maintains the transmit-specific API while delegating
//! geometric computations to the Single Source of Truth in the analysis layer.
//!
//! # Architectural Intent
//!
//! ## Layer Separation
//!
//! ```text
//! Domain Layer (this module)
//!   ↓ hardware control API
//!   ↓ transducer configuration
//!   ↓ uses (accessor pattern)
//! Math Layer (geometry::delays)
//!   ↓ pure geometric delay calculations
//!   ↓ mathematical foundations
//! ```
//!
//! ## Design Rationale
//!
//! - **Domain Layer** (this module):
//!   - Hardware-specific types (`BeamformingMode`, `BeamformingCalculator`)
//!   - Transducer control interface
//!   - Configuration and state management
//!
//! - **Math Layer** (`math::geometry::delays`):
//!   - Pure geometric calculations (SSOT)
//!   - Shared by transmit AND receive beamforming
//!   - No hardware coupling
//!
//! ## SSOT Enforcement
//!
//! - ✅ **Geometric delay calculations**: Delegated to `math::geometry::delays`
//! - ✅ **No duplicate implementations**: Distance, phase delay, steering computations unified
//! - ✅ **Domain-specific logic**: Hardware modes, element configuration remain here
//!
//! # Usage
//!
//! ```rust,ignore
//! use kwavers_transducer::transducers::phased_array::beamforming::{
//!     BeamformingCalculator, BeamformingMode
//! };
//!
//! let calculator = BeamformingCalculator::with_medium(1540.0, 1e6);
//!
//! // Calculate delays for focusing
//! let element_positions = vec![(0.0, 0.0, 0.0), (0.001, 0.0, 0.0)];
//! let delays = calculator.calculate_focus_delays(&element_positions, (0.0, 0.0, 0.05))?;
//! ```

use kwavers_core::error::KwaversResult;
use kwavers_math::geometry::delays;

#[cfg(test)]
mod tests;

/// Beamforming modes for phased array control.
///
/// Specifies the desired beam configuration for transmit focusing or steering.
/// Each mode corresponds to a specific delay profile applied to array elements.
///
/// # Hardware Control Context
///
/// These modes translate high-level imaging intent (where to focus, which direction
/// to steer) into phase delays for transducer element excitation.
#[derive(Debug, Clone)]
pub enum BeamformingMode {
    /// Focus at specific point (x, y, z) (m).
    ///
    /// Applies delays to focus acoustic energy at a target point in space.
    /// Used for B-mode imaging, therapy focusing, and synthetic aperture transmit.
    Focus { target: (f64, f64, f64) },

    /// Steer beam to angle (theta, phi) (rad).
    ///
    /// Creates a plane wave propagating in the specified spherical direction.
    /// Used for plane wave imaging and sector scanning.
    ///
    /// - `theta`: Polar angle from z-axis [0, π]
    /// - `phi`: Azimuthal angle in xy-plane [0, 2π]
    Steer { theta: f64, phi: f64 },

    /// Custom transmit phase delays (rad), one per element.
    ///
    /// Each phase `φ_i` is applied as the firing time shift `τ_i = φ_i/(2πf)`
    /// at the array frequency `f`: element `i` emits `w_i·s(t − τ_i)`, the same
    /// convention as the `Focus`, `Steer` and `PlaneWave` laws. Values should
    /// be non-negative, since an element emits nothing before it fires. Used
    /// for coded excitation, arbitrary wavefront synthesis, or hardware
    /// calibration.
    Custom { delays: Vec<f64> },

    /// Plane wave transmission in Cartesian direction.
    ///
    /// Creates a plane wave propagating along the specified unit vector.
    /// Equivalent to `Steer` but using Cartesian coordinates for convenience.
    PlaneWave { direction: (f64, f64, f64) },
}

/// Beamforming calculator for phased array transducers.
///
/// Computes phase delays for transmit beamforming based on array geometry,
/// medium properties, and desired beam configuration.
///
/// # Mathematical Foundation
///
/// Delegates geometric calculations to `math::geometry::delays`
/// (SSOT). This wrapper maintains hardware-specific API and conversions.
///
/// # Invariants
///
/// - `sound_speed` > 0 and finite
/// - `frequency` > 0 and finite
/// - Element positions must be finite
///
/// # Examples
///
/// ```rust,ignore
/// let calculator = BeamformingCalculator::with_medium(1540.0, 1e6);
///
/// // Linear array
/// let positions = (0..64)
///     .map(|i| (i as f64 * 0.3e-3, 0.0, 0.0))
///     .collect::<Vec<_>>();
///
/// // Focus at 5cm depth
/// let delays = calculator.calculate_focus_delays(&positions, (0.0, 0.0, 0.05))?;
/// ```
#[derive(Debug)]
pub struct BeamformingCalculator {
    /// Speed of sound in medium (m/s)
    sound_speed: f64,
    /// Operating frequency (Hz)
    frequency: f64,
}

impl BeamformingCalculator {
    /// Create calculator with medium properties.
    ///
    /// # Arguments
    ///
    /// * `sound_speed` - Speed of sound in m/s (must be positive)
    /// * `frequency` - Operating frequency in Hz (must be positive)
    ///
    /// # Panics
    ///
    /// This constructor does not validate inputs (performance optimization for
    /// hot paths). Validation occurs during delay calculation.
    #[must_use]
    pub fn with_medium(sound_speed: f64, frequency: f64) -> Self {
        Self {
            sound_speed,
            frequency,
        }
    }

    /// Calculate phase delays for focusing at a target point.
    ///
    /// # Arguments
    ///
    /// * `element_positions` - Array element positions as (x, y, z) tuples (m)
    /// * `target` - Target focal point as (x, y, z) (m)
    ///
    /// # Returns
    ///
    /// Vector of phase delays (rad), one per element. Delays are normalized
    /// such that all values are non-negative (relative to maximum distance).
    ///
    /// # Delegation
    ///
    /// Delegates to `math::geometry::delays::focus_phase_delays`.
    ///
    /// # Errors
    /// - Returns `KwaversError::InvalidInput` if `element_positions` is empty
    ///   or non-finite, `target` is non-finite, the medium properties are not
    ///   positive and finite, or every element sits on the target.
    pub fn calculate_focus_delays(
        &self,
        element_positions: &[(f64, f64, f64)],
        target: (f64, f64, f64),
    ) -> KwaversResult<Vec<f64>> {
        Ok(delays::focus_phase_delays(
            element_positions,
            target.into(),
            self.frequency,
            self.sound_speed,
        )?
        .into_vec())
    }

    /// Calculate phase delays for beam steering to spherical angles.
    ///
    /// # Arguments
    ///
    /// * `element_positions` - Array element positions as (x, y, z) tuples (m)
    /// * `theta` - Polar angle from z-axis (rad), range [0, π]
    /// * `phi` - Azimuthal angle in xy-plane (rad), range [0, 2π]
    ///
    /// # Returns
    ///
    /// Vector of transmit phase delays (rad), one per element, in the same
    /// delay convention as [`Self::calculate_focus_delays`]: `φ_i = ω τ_i` with
    /// `τ_i = (n̂·r_i − min_j n̂·r_j)/c`, so elements farther along the steering
    /// direction fire later and all values are non-negative.
    ///
    /// # Spherical Coordinate Convention
    ///
    /// ```text
    /// x = sin(θ)·cos(φ)
    /// y = sin(θ)·sin(φ)
    /// z = cos(θ)
    /// ```
    ///
    /// # Delegation
    ///
    /// Delegates to `math::geometry::delays::spherical_steering_firing_delays`.
    ///
    /// # Errors
    /// - Returns `KwaversError::InvalidInput` if the angles are non-finite,
    ///   `element_positions` is empty or non-finite, or the medium properties
    ///   are not positive and finite.
    pub fn calculate_steering_delays(
        &self,
        element_positions: &[(f64, f64, f64)],
        theta: f64,
        phi: f64,
    ) -> KwaversResult<Vec<f64>> {
        let firing = delays::spherical_steering_firing_delays(
            element_positions,
            theta,
            phi,
            self.sound_speed,
        )?;
        Ok(delays::firing_to_phase_delays(firing, self.frequency)?.into_vec())
    }

    /// Calculate phase delays for plane wave transmission.
    ///
    /// # Arguments
    ///
    /// * `element_positions` - Array element positions as (x, y, z) tuples (m)
    /// * `direction` - Propagation direction as (x, y, z) tuple (must be unit vector)
    ///
    /// # Returns
    ///
    /// Vector of transmit phase delays (rad), one per element, `φ_i = ω τ_i`
    /// with `τ_i` from `plane_wave_firing_delays` (non-negative).
    ///
    /// # Delegation
    ///
    /// Delegates to `math::geometry::delays::plane_wave_firing_delays`.
    ///
    /// # Errors
    /// - Returns `KwaversError::InvalidInput` if `direction` is not a unit
    ///   vector, `element_positions` is empty or non-finite, or the medium
    ///   properties are not positive and finite.
    pub fn calculate_plane_wave_delays(
        &self,
        element_positions: &[(f64, f64, f64)],
        direction: (f64, f64, f64),
    ) -> KwaversResult<Vec<f64>> {
        let firing = delays::plane_wave_firing_delays(
            element_positions,
            direction.into(),
            self.sound_speed,
        )?;
        Ok(delays::firing_to_phase_delays(firing, self.frequency)?.into_vec())
    }

    /// Calculate beam width for given aperture configuration.
    ///
    /// Estimates the angular resolution (Rayleigh criterion) for the array.
    ///
    /// # Arguments
    ///
    /// * `aperture_size` - Physical size of array aperture (m)
    ///
    /// # Returns
    ///
    /// Beam width in radians (angular resolution).
    ///
    /// # Mathematical Definition
    ///
    /// ```text
    /// Δθ ≈ 1.22 · λ / D
    /// ```
    ///
    /// # Delegation
    ///
    /// Delegates to `math::geometry::delays::calculate_beam_width`.
    /// # Panics
    /// - Panics if `Beam width calculation failed`.
    ///
    #[must_use]
    pub fn calculate_beam_width(&self, aperture_size: f64) -> f64 {
        delays::calculate_beam_width(aperture_size, self.frequency, self.sound_speed)
            .expect("Beam width calculation failed")
    }

    /// Calculate focal zone depth (depth of field).
    ///
    /// Estimates the axial extent over which the beam remains focused.
    ///
    /// # Arguments
    ///
    /// * `aperture_size` - Physical size of array aperture (m)
    /// * `focal_distance` - Distance from array to focal point (m)
    ///
    /// # Returns
    ///
    /// Depth of field in meters (axial extent around focal point).
    ///
    /// # Mathematical Definition
    ///
    /// ```text
    /// DOF ≈ 7 · λ · F²
    /// ```
    ///
    /// where F = focal_distance / aperture_size (f-number).
    ///
    /// # Delegation
    ///
    /// Delegates to `math::geometry::delays::calculate_focal_zone`.
    /// # Panics
    /// - Panics if `Focal zone calculation failed`.
    ///
    #[must_use]
    pub fn calculate_focal_zone(&self, aperture_size: f64, focal_distance: f64) -> f64 {
        delays::calculate_focal_zone(
            aperture_size,
            focal_distance,
            self.frequency,
            self.sound_speed,
        )
        .expect("Focal zone calculation failed")
    }
}
