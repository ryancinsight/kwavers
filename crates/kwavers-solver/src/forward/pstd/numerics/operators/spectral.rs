//! Spectral operators for pseudospectral methods
//!
//! Implements k-space differentiation and filtering operators for the
//! generalized spectral solver.
//!
//! References:
//! - Treeby & Cox (2010) J. Biomed. Opt. 15(2)
//! - Liu, Q. H. (1997) "The PSTD algorithm" MOTL 15(3)

use kwavers_core::error::KwaversResult;
use kwavers_grid::Grid;
use kwavers_math::fft::kspace_max_wavenumber;
use kwavers_medium::Medium;
use leto::Array3;

use crate::forward::pstd::config::PSTDConfig;
use crate::forward::pstd::numerics::spectral_correction::{
    compute_spectral_correction, SpectralCorrectionConfig,
};

/// Spectral operator collection for k-space methods
#[derive(Debug, Clone)]
pub struct SpectralOperators {
    pub kx: Array3<f64>,
    pub ky: Array3<f64>,
    pub kz: Array3<f64>,
    pub filter: Option<Array3<f64>>,
    pub k_max: f64,
}

use crate::pstd::utils::{compute_anti_aliasing_filter, compute_wavenumbers};

/// Initialize spectral operators and correction factors for `medium`.
///
/// `c_ref` is [`kwavers_medium::reference_sound_speed_with`] of `medium` on
/// `grid` under `config.reference_sound_speed`, the policy FDTD shares
/// (#1865); see
/// [`build_spectral_operators`].
///
/// # Errors
/// - Returns [`Err`] if a sampled sound speed is non-finite or not positive.
///
///
/// # Panics
///
/// Panics if a caller-supplied shape or an internal solver state violates
/// the precondition required by this operation.
pub fn initialize_spectral_operators(
    config: &PSTDConfig,
    grid: &Grid,
    medium: &dyn Medium,
) -> KwaversResult<(SpectralOperators, Array3<f64>, f64, f64)> {
    let c_ref =
        kwavers_medium::reference_sound_speed_with(medium, grid, config.reference_sound_speed)?;
    Ok(build_spectral_operators(config, grid, c_ref))
}

/// Spectral operators and correction factors for reference speed `c_ref`.
///
/// Kappa is computed via [`compute_spectral_correction`] — the single canonical
/// path in `numerics::spectral_correction`, without interpolation compensation.
/// Returns `(operators, κ, k_max, c_ref)`.
///
/// # Panics
///
/// Panics if a caller-supplied shape or an internal solver state violates
/// the precondition required by this operation.
#[must_use]
pub fn build_spectral_operators(
    config: &PSTDConfig,
    grid: &Grid,
    c_ref: f64,
) -> (SpectralOperators, Array3<f64>, f64, f64) {
    let (mut k_ops, k_max) = compute_k_operators(grid);

    // Initialize anti-aliasing filter if enabled
    if config.anti_aliasing.enabled {
        k_ops.filter = Some(compute_anti_aliasing_filter(
            grid,
            config.anti_aliasing.cutoff,
            config.anti_aliasing.order,
        ));
    }

    // Use the canonical temporal correction, without spatial compensation.
    let correction_config = SpectralCorrectionConfig {
        enabled: config.spectral_correction.enabled,
        method: config.spectral_correction.method,
    };
    let kappa_nd = compute_spectral_correction(grid, &correction_config, config.dt, c_ref);
    let kappa = Array3::from_shape_vec(
        [grid.nx, grid.ny, grid.nz],
        kappa_nd.iter().copied().collect(),
    )
    .expect("spectral correction length must match grid shape");

    (k_ops, kappa, k_max, c_ref)
}

/// Compute k-space operators for spectral differentiation, with the largest
/// wavenumber the grid carries ([`kspace_max_wavenumber`]).
pub fn compute_k_operators(grid: &Grid) -> (SpectralOperators, f64) {
    let (kx, ky, kz) = compute_wavenumbers(grid);

    // Largest wavenumber the grid carries, the value the stability gate and
    // the absorption operators share (#1865).
    let k_max = kspace_max_wavenumber([grid.nx, grid.ny, grid.nz], [grid.dx, grid.dy, grid.dz]);

    let operators = SpectralOperators {
        kx,
        ky,
        kz,
        filter: None,
        k_max,
    };
    (operators, k_max)
}

#[cfg(test)]
mod tests;
