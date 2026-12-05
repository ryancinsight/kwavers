//! Unified spectral correction module for spectral methods
//!
//! This module provides a theoretically correct spectral correction that accounts
//! for both spatial and temporal discretization errors in pseudospectral methods.
//!
//! # Theory
//!
//! Spatial derivatives in the pseudospectral method are spectral (FFT-based)
//! and carry **no** finite-difference modified-wavenumber error. The only
//! dispersion to correct is the leapfrog *time* integration: multiplying the
//! spectral derivative `i·k` by the Treeby & Cox (2010) factor
//! `κ = sinc(c_ref·dt·|k|/2)` makes the leapfrog update reproduce the exact
//! plane-wave propagator `exp(±i·c·|k|·dt)` at `c = c_ref`.
//!
//! Incorrect finite-difference and reciprocal correction variants were removed
//! (issue #1257). Use `Treeby2010` for the temporal correction.
//!
//! # References
//!
//! - Liu, Q. H. (1997). "The PSTD algorithm: A time-domain method requiring only
//!   two cells per wavelength." Microwave and Optical Technology Letters, 15(3), 158-165.
//! - Treeby, B. E., & Cox, B. T. (2010). "MATLAB toolbox for the simulation and
//!   reconstruction of photoacoustic wave fields." Journal of Biomedical Optics, 15(2).

use kwavers_grid::Grid;
use leto::Array3;
use serde::{Deserialize, Serialize};

mod corrections;
mod diagnostics;

#[cfg(test)]
mod tests;

pub use corrections::apply_correction;
pub use diagnostics::{compute_dispersion_error, compute_numerical_phase_velocity};

/// Spectral correction configuration
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct SpectralCorrectionConfig {
    /// Enable spectral correction
    pub enabled: bool,
    /// Correction method
    pub method: SpectralCorrectionMethod,
    /// CFL number for stability
    pub cfl_number: f64,
    /// Historical correction cap; the exact temporal sinc is not clipped.
    pub max_correction: f64,
}

/// Correction method selection.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub enum SpectralCorrectionMethod {
    /// Treeby & Cox (2010) exact temporal sinc correction.
    Treeby2010,
    /// Sinc correction (spatial only)
    SincSpatial,
}

impl Default for SpectralCorrectionConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            // Treeby & Cox 2010 canonical kappa = sinc(c_ref·dt·|k|/2),
            // matching k-wave-python's `kspace_solver.py` default.
            method: SpectralCorrectionMethod::Treeby2010,
            cfl_number: 0.3,
            max_correction: 2.0,
        }
    }
}

/// Compute spectral correction factors with proper dispersion correction
///
/// The temporal sinc correction is evaluated without clipping.
///
/// # Arguments
/// * `grid` - Computational grid
/// * `config` - Spectral correction configuration
/// * `dt` - Time step
/// * `c_ref` - Reference sound speed
///
/// # Returns
/// Array of spectral correction factors (κ)
pub fn compute_spectral_correction(
    grid: &Grid,
    config: &SpectralCorrectionConfig,
    dt: f64,
    c_ref: f64,
) -> Array3<f64> {
    if !config.enabled {
        return grid.array_fill(1.0);
    }

    corrections::compute_spectral_correction_dispatch(
        grid,
        config.method,
        dt,
        c_ref,
        config.cfl_number,
        config.max_correction,
    )
}
