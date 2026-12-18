//! Acoustic properties implementation for heterogeneous media
//!
//! **Single Responsibility**: Pure acoustic property access per SOLID principles
//! **Evidence-Based**: Following Hamilton & Blackstock (1998) acoustic theory

use crate::heterogeneous::core::HeterogeneousMedium;
use crate::{
    acoustic::AcousticProperties,
    core::{
        floor_physical, ArrayAccess, CoreMedium, MIN_PHYSICAL_DENSITY, MIN_PHYSICAL_SOUND_SPEED,
    },
};
use aequitas::systems::si::quantities::{
    Dimensionless, Frequency, MassDensity, ReciprocalLength, Velocity,
};
use kwavers_core::constants::acoustic_parameters::REFERENCE_FREQUENCY_HZ;
use kwavers_core::error::{KwaversError, KwaversResult, ValidationError};
use kwavers_grid::Grid;

impl CoreMedium for HeterogeneousMedium {
    /// Get sound speed at grid point with the floor for finite positive values.
    ///
    /// Invalid raw data must remain visible to the shared stability checks,
    /// rather than being turned into a plausible positive speed by `max`.
    #[inline]
    fn sound_speed(&self, i: usize, j: usize, k: usize) -> Velocity<f64> {
        Velocity::from_base(floor_physical(
            self.sound_speed[[i, j, k]],
            MIN_PHYSICAL_SOUND_SPEED,
        ))
    }

    /// Get density at grid point with the floor for finite positive values.
    ///
    /// A NaN, infinite or non-positive density passes through, like the sound
    /// speed, for the solvers' construction check to refuse (#1865); `max`
    /// turned a NaN into 1 kg/m³.
    #[inline]
    fn density(&self, i: usize, j: usize, k: usize) -> MassDensity<f64> {
        MassDensity::from_base(floor_physical(
            self.density[[i, j, k]],
            MIN_PHYSICAL_DENSITY,
        ))
    }

    /// Get nonlinearity parameter at grid point
    #[inline]
    fn nonlinearity(&self, i: usize, j: usize, k: usize) -> Dimensionless<f64> {
        Dimensionless::from_base(self.nonlinearity[[i, j, k]])
    }

    fn absorption_fraction(&self, i: usize, j: usize, k: usize) -> f64 {
        self.absorption_fraction_at([i, j, k])
    }

    /// Get absorption coefficient at grid point
    #[inline]
    fn absorption(&self, i: usize, j: usize, k: usize) -> ReciprocalLength<f64> {
        self.absorption.get([i, j, k])
    }

    /// Get maximum sound speed in the medium
    fn max_sound_speed(&self) -> Velocity<f64> {
        Velocity::from_base(
            crate::try_max_sound_speed(&self.sound_speed)
                .map(|c| c.max(MIN_PHYSICAL_SOUND_SPEED))
                .unwrap_or(f64::NAN),
        )
    }

    /// Get reference frequency for absorption calculations
    fn reference_frequency(&self) -> Frequency<f64> {
        self.reference_frequency
    }

    /// Check if medium properties are spatially varying
    #[inline]
    fn is_homogeneous(&self) -> bool {
        false
    }

    /// Validate medium properties against grid dimensions
    /// # Errors
    /// - Returns [`KwaversError::Validation`] if the precondition for a Validation-class constraint is violated.
    /// - Propagates any `KwaversError` returned by called functions.
    ///
    fn validate(&self, grid: &Grid) -> KwaversResult<()> {
        let (nx, ny, nz) = (grid.nx, grid.ny, grid.nz);
        let expected_shape = [nx, ny, nz];

        for actual_shape in [self.density.shape(), self.sound_speed.shape()] {
            if actual_shape != expected_shape {
                return Err(KwaversError::Validation(
                    ValidationError::DimensionMismatch {
                        expected: format!("{expected_shape:?}"),
                        actual: format!("{actual_shape:?}"),
                    },
                ));
            }
        }

        Ok(())
    }
}

impl ArrayAccess for HeterogeneousMedium {
    /// Get sound speed array view (zero-copy)
    fn sound_speed_array(&self) -> leto::ArrayView3<'_, f64> {
        self.sound_speed.view()
    }

    /// Get density array view (zero-copy)  
    fn density_array(&self) -> leto::ArrayView3<'_, f64> {
        self.density.view()
    }

    /// Get nonlinearity array view (zero-copy)
    fn nonlinearity_array(&self) -> leto::ArrayView3<'_, f64> {
        self.nonlinearity.view()
    }

    /// Get absorption array view (zero-copy)
    fn absorption_array(&self) -> leto::ArrayView3<'_, f64> {
        self.absorption.base().view()
    }
}

impl AcousticProperties for HeterogeneousMedium {
    /// Absorption coefficient at continuous coordinates and frequency.
    ///
    /// **Theorem (Szabo power-law absorption, Szabo 1994 J.Acoust.Soc.Am.).**
    /// The frequency-dependent absorption coefficient α(f) [Np/m] satisfies
    ///
    /// ```text
    ///   α(f) = α₀_Np · (f / f_ref)^y
    /// ```
    ///
    /// where α₀_Np is the reference absorption in Np/m stored in
    /// `self.absorption` (dB prefactors convert `× DB_TO_NP × 100` at every
    /// fill; see the storage convention in `crate::core`), and y is the
    /// per-voxel power-law exponent stored in `self.alpha_power`.  Both α₀
    /// and y are trilinearly interpolated when `use_trilinear_interpolation`
    /// is set. Nonzero loss with an invalid reference returns NaN, as does
    /// scaling active loss away from the reference with a nonfinite exponent.
    fn absorption_coefficient(
        &self,
        x: f64,
        y: f64,
        z: f64,
        grid: &Grid,
        frequency: f64,
    ) -> ReciprocalLength<f64> {
        let reference_loss =
            ReciprocalLength::from_base(self.lookup_field(self.absorption.base(), x, y, z, grid));
        if reference_loss.into_base() == 0.0 {
            return reference_loss;
        }
        let reference_hz = self.reference_frequency.into_base();
        // Public fields permit unchecked values. Signal invalid active loss rather
        // than letting (finite / infinity)^y silently produce a lossless voxel.
        if !reference_hz.is_finite() || reference_hz <= 0.0 {
            return ReciprocalLength::from_base(f64::NAN);
        }
        if frequency == reference_hz {
            return reference_loss;
        }
        let exponent = self.alpha_power(x, y, z, grid);
        if !exponent.is_finite() {
            return ReciprocalLength::from_base(f64::NAN);
        }
        let freq_ratio = Frequency::from_base(frequency) / self.reference_frequency;
        reference_loss * freq_ratio.into_base().powf(exponent)
    }

    /// Power-law prefactor in Np/m at the trait's fixed 1 MHz reference.
    ///
    /// The indexed and array accessors expose storage at the medium's own
    /// reference instead. Normalize here, so spectral consumers can keep a
    /// single reference convention even when the stored material uses another.
    /// A solver substituting its own exponent retains the 1 MHz anchor, not
    /// the original attenuation curve.
    fn alpha_coefficient(&self, x: f64, y: f64, z: f64, grid: &Grid) -> ReciprocalLength<f64> {
        self.absorption_coefficient(x, y, z, grid, REFERENCE_FREQUENCY_HZ)
    }

    /// Per-voxel power-law exponent y at the given continuous coordinates.
    ///
    /// Used by solvers that need the exponent separately from the absorption
    /// coefficient (e.g. fractional-Laplacian PSTD absorber).
    fn alpha_power(&self, x: f64, y: f64, z: f64, grid: &Grid) -> f64 {
        self.lookup_field(self.alpha_power.base(), x, y, z, grid)
    }
}
