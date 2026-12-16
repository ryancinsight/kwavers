//! Absorption model for the FDTD dispatch (#1293).
//!
//! The dispatch selects absorption under the same condition as the PSTD
//! dispatch, [`power_law_absorption_mode`]: a caller coefficient or any
//! absorbing voxel in the medium. The FDTD solver realises a power law with
//! relaxation memory variables fitted per voxel to the medium's own `α₀(x)`
//! and `y(x)` (Pinton et al. 2009, IEEE TUFFC 56(3); Blanch et al. 1995,
//! Geophysics 60(1)), so it needs the band the fit must hold over. The request
//! carries no source spectrum, so the band is the one the grid resolves:
//!
//! - upper edge `c_min / (MIN_PPW·h_max)`, the highest frequency with six
//!   points per wavelength on the coarsest non-singleton axis. Fitting arms
//!   past it, up to the grid Nyquist `c_min/(2h)`, puts relaxation times near
//!   `Δt` and over-attenuates the resolved band (22 % at 7.5 points per
//!   wavelength in the dispatch test), so the band stops where the grid stops
//!   carrying the wave accurately;
//! - lower edge one decade below, fitted by three arms to about 0.2 % (the
//!   solver's own figure). Below it the relaxation loss falls off as `f²`,
//!   under the power law, but there `α ≤ α(f_hi)/10` for `y ≥ 1`.

use crate::dispatch::pstd::power_law_absorption_mode;
use crate::types::SimulationRunRequest;
use kwavers_core::constants::numerical::MIN_PPW;
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_physics::acoustics::mechanics::absorption::AbsorptionMode;
use kwavers_solver::forward::fdtd::config::FdtdAbsorption;

/// Relaxation arms for the one-decade fit band.
const RELAXATION_ARMS: usize = 3;

/// The FDTD absorption model for `req`.
///
/// # Errors
///
/// Returns [`KwaversError::FeatureNotAvailable`] for a caller coefficient
/// (`NonlinearConfig::alpha_coeff > 0`, k-Wave's `medium.alpha_coeff` set on
/// the run): the relaxation fit reads the coefficient and exponent from the
/// medium per voxel, so a run-level override would be silently dropped.
pub(super) fn fdtd_absorption(req: &SimulationRunRequest<'_>) -> KwaversResult<FdtdAbsorption> {
    let nl = req.nonlinear.cloned().unwrap_or_default();
    match power_law_absorption_mode(req.medium, req.grid, nl.alpha_coeff, nl.alpha_power) {
        AbsorptionMode::PowerLaw {
            alpha_coeff: Some(alpha_coeff),
            ..
        } => Err(KwaversError::FeatureNotAvailable(format!(
            "FDTD absorption is fitted to the medium's own alpha coefficient and exponent; \
             the run-level alpha_coeff = {alpha_coeff} dB/(MHz^y cm) cannot be applied. Set \
             the coefficient on the medium, or select SolverType::PSTD"
        ))),
        AbsorptionMode::PowerLaw { .. } => Ok(resolved_band_relaxation(req)),
        _ => Ok(FdtdAbsorption::Lossless),
    }
}

/// Relaxation absorption fitted over the decade below the grid's resolved
/// frequency limit.
fn resolved_band_relaxation(req: &SimulationRunRequest<'_>) -> FdtdAbsorption {
    let grid = req.grid;
    let h_max = [(grid.nx, grid.dx), (grid.ny, grid.dy), (grid.nz, grid.dz)]
        .iter()
        .filter(|(n, _)| *n > 1)
        .map(|&(_, h)| h)
        .fold(0.0_f64, f64::max);
    let h_max = if h_max > 0.0 { h_max } else { grid.dx };
    let c_min = req
        .medium
        .sound_speed_array()
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let band_max_hz = c_min / (MIN_PPW * h_max);
    let band_min_hz = band_max_hz / 10.0;
    // A non-positive sound speed is refused by the solver's relaxation fit at
    // construction, so it fails loudly there rather than here.
    FdtdAbsorption::PowerLawRelaxation {
        reference_frequency_hz: (band_min_hz * band_max_hz).sqrt(),
        band_min_hz,
        band_max_hz,
        relaxation_arms: RELAXATION_ARMS,
    }
}
