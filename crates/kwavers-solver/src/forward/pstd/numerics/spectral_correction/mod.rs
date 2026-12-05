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
//! Earlier variants in this module compensated a finite-difference
//! modified wavenumber (`k_mod = 2·sin(k·dx/2)/dx`) or applied the reciprocal
//! correction; both move κ the wrong way (κ > 1) for a spectral method. They
//! are retained only as deprecated aliases of the sinc correction (issue
//! #1257); see [`SpectralCorrectionMethod`].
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
    /// Maximum correction factor (for stability)
    pub max_correction: f64,
}

/// Correction method selection
///
/// Only [`Treeby2010`](Self::Treeby2010) computes a distinct correction: the
/// exact k-space factor `κ = sinc(c_ref·dt·|k|/2)` of Treeby & Cox (2010),
/// Eq. 18. `ExactDispersion`, `LiuPSTD`, and `LowDispersionPSTD` are
/// **deprecated aliases** kept for serde compatibility of saved
/// configurations; they now compute the identical sinc correction (see
/// issue #1257). Their historical formulas were incorrect for a spectral
/// method: they compensated a finite-difference modified-wavenumber error
/// that spectral derivatives do not have, or applied the *reciprocal* of the
/// leapfrog correction, producing `κ > 1` (and, for the FD-based form,
/// `κ·x > 1` instability near Nyquist).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub enum SpectralCorrectionMethod {
    /// Deprecated alias of [`Treeby2010`](Self::Treeby2010) — computes the
    /// exact sinc correction `κ = sinc(c_ref·dt·|k|/2)`. (Historically an
    /// FD modified-wavenumber compensation; not applicable to spectral
    /// derivatives.)
    #[deprecated = "alias of Treeby2010: the FD modified-wavenumber compensation does not apply to spectral derivatives"]
    ExactDispersion,
    /// Treeby & Cox (2010) methodology: `κ = sinc(c_ref·dt·|k|/2)`.
    Treeby2010,
    /// Deprecated alias of [`Treeby2010`](Self::Treeby2010) — computes the
    /// exact sinc correction `κ = sinc(c_ref·dt·|k|/2)`. (Historically the
    /// Liu (1995) PSTD factor, which exceeds 1 and grows with `k`.)
    #[deprecated = "alias of Treeby2010: the historical Liu PSTD factor moves kappa the wrong way (kappa > 1)"]
    LiuPSTD,
    /// Deprecated alias of [`Treeby2010`](Self::Treeby2010) — computes the
    /// exact sinc correction `κ = sinc(c_ref·dt·|k|/2)`. (Historically
    /// `κ = x/sin(x)`, the reciprocal of the correction.)
    #[deprecated = "alias of Treeby2010: the historical form x/sin(x) is the reciprocal of the correction"]
    LowDispersionPSTD,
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
/// This implements the theoretically correct spectral correction that accounts
/// for both spatial and temporal discretization errors.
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
