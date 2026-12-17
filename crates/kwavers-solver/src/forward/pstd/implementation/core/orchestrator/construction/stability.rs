//! k-space stability gate of the first-order PSTD propagator (#1853).
//!
//! The first-order system multiplies both spectral derivatives by
//! `κ = sinc(c_ref·Δt·|k|/2)` (Treeby & Cox 2010, J. Biomed. Opt. 15(2)
//! 021314, Eq. 11) with `c_ref` the medium's maximum sound speed, or by
//! `κ = 1` when the correction is disabled. Its leapfrog step is stable up to
//! `2/(c_ref·k_max)·asin(c_ref/c_max)` (k-Wave `checkStability.m`), the bound
//! spectral FDTD applies too, through the same `kwavers_math` functions.
//! With `c_ref = c_max` that bound is infinite; it is finite when the
//! correction is off (`2/(c_max·k_max)`) or when `c_ref` falls below the
//! sampled `c_max`.

use crate::forward::pstd::config::{KSpaceMethod, PSTDConfig};
use kwavers_core::error::{ConfigError, KwaversError, KwaversResult};
use kwavers_grid::Grid;
use kwavers_math::fft::{kspace_max_wavenumber, kspace_time_step_limit};
use leto::Array3;

/// Refuse `config.dt` past the k-space bound of the operator built with
/// reference speed `c_ref` for the sampled sound speed `c0`, and any
/// non-finite speed: `f64::max` drops a NaN from the `c_max` fold and
/// `dt > NaN` is false, so a NaN would otherwise pass the gate.
pub(super) fn validate(
    config: &PSTDConfig,
    grid: &Grid,
    c_ref: f64,
    c0: &Array3<f64>,
) -> KwaversResult<()> {
    let non_finite = |parameter: &str, value: f64| {
        KwaversError::Config(ConfigError::InvalidValue {
            parameter: parameter.to_owned(),
            value: value.to_string(),
            constraint: "sound speed must be finite".to_owned(),
        })
    };
    if let Some(&c) = c0.iter().find(|c| !c.is_finite()) {
        return Err(non_finite("sound_speed", c));
    }
    if !c_ref.is_finite() {
        return Err(non_finite("reference_sound_speed", c_ref));
    }
    // The second-order cosine recurrence is exact per mode, hence
    // unconditionally stable.
    if config.kspace_method != KSpaceMethod::KSpaceFirstOrder {
        return Ok(());
    }
    let reference_speed = if config.spectral_correction.enabled {
        c_ref
    } else {
        0.0
    };
    let c_max = c0.iter().copied().fold(0.0_f64, f64::max);
    let k_max = kspace_max_wavenumber([grid.nx, grid.ny, grid.nz], [grid.dx, grid.dy, grid.dz]);
    let limit = kspace_time_step_limit(reference_speed, c_max, k_max);
    // `dt` is finite (`validate_time_step`) and so are the speeds, so the
    // limit is finite or infinite, never NaN.
    if config.dt > limit {
        return Err(KwaversError::Config(ConfigError::InvalidValue {
            parameter: "dt".to_owned(),
            value: config.dt.to_string(),
            constraint: format!(
                "time step exceeds the k-space stability limit dt_max = {limit:.6e} s \
                 (c_ref = {reference_speed} m/s, c_max = {c_max} m/s)"
            ),
        }));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
