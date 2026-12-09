use leto::Array3;
use moirai_parallel::{enumerate_mut_with, Adaptive};

use kwavers_core::error::{ConfigError, KwaversError, KwaversResult};
use kwavers_grid::Grid;

use super::super::super::config::{FdtdConfig, TemporalScheme};

/// Divisor the Yoshida-4 composition imposes on the stable step.
///
/// The composition's central sub-step carries weight
/// `w0 = -2^(1/3) / (2 - 2^(1/3))`, `|w0| = 1.702_414_383_919_315_3`, so the
/// largest sub-step actually taken is `|w0| · dt` and the stability bound on
/// the caller's `dt` shrinks by that factor (see `TemporalScheme::Yoshida4`).
const YOSHIDA4_CFL_DIVISOR: f64 = 1.702_414_383_919_315_3;

/// Reject a time step the configured scheme cannot stably take (#1358).
///
/// The bound is the scheme's von Neumann limit — the same Courant limit
/// `max_stable_dt` derives from, but **without** the caller's `cfl_factor`
/// safety margin: a `dt` past this bound is unstable for every safety
/// factor, so construction refuses it instead of running a simulation
/// whose field grows without bound. For `Yoshida4` the bound is divided
/// by [`YOSHIDA4_CFL_DIVISOR`], because the composition's central sub-step
/// is that much longer than `dt`.
///
/// `cfl_limit` is the dimensionless Courant limit of the active spatial
/// scheme (staggered stencil or collocated table); `c_max` is the largest
/// sound speed in the sampled medium.
pub(super) fn validate_dt_against_cfl(
    config: &FdtdConfig,
    grid: &Grid,
    cfl_limit: f64,
    c_max: f64,
) -> KwaversResult<()> {
    if !config.dt.is_finite() || config.dt <= 0.0 {
        return Err(KwaversError::Config(ConfigError::InvalidValue {
            parameter: "dt".to_owned(),
            value: config.dt.to_string(),
            constraint: "time step must be positive and finite".to_owned(),
        }));
    }
    if !(c_max.is_finite() && c_max > 0.0) {
        // No positive sound speed anywhere in the medium: no wave
        // propagates, so no CFL bound applies.
        return Ok(());
    }
    let min_dx = grid.dx.min(grid.dy).min(grid.dz);
    let mut dt_max = cfl_limit * min_dx / c_max;
    if config.temporal_scheme == TemporalScheme::Yoshida4 {
        dt_max /= YOSHIDA4_CFL_DIVISOR;
    }
    if config.dt > dt_max {
        return Err(KwaversError::Config(ConfigError::InvalidValue {
            parameter: "dt".to_owned(),
            value: config.dt.to_string(),
            constraint: format!(
                "time step exceeds the CFL stability limit dt_max = {dt_max:.6e} s \
                 (Courant limit {cfl_limit:.6} x min_dx {min_dx:.6e} m / c_max {c_max:.6} m/s{})",
                if config.temporal_scheme == TemporalScheme::Yoshida4 {
                    format!(", divided by the Yoshida-4 factor {YOSHIDA4_CFL_DIVISOR:.6}")
                } else {
                    String::new()
                }
            ),
        }));
    }
    Ok(())
}

pub(super) fn fill_rho_c_squared(output: &mut Array3<f64>, rho0: &Array3<f64>, c0: &Array3<f64>) {
    assert_eq!(
        output.shape(),
        rho0.shape(),
        "invariant: FDTD rho*c^2 output shape matches density field"
    );
    assert_eq!(
        output.shape(),
        c0.shape(),
        "invariant: FDTD rho*c^2 output shape matches sound-speed field"
    );

    if let (Some(output_values), Some(rho_values), Some(c_values)) =
        (output.as_slice_mut(), rho0.as_slice(), c0.as_slice())
    {
        enumerate_mut_with::<Adaptive, _, _>(output_values, |index, value| {
            let c = c_values[index];
            *value = rho_values[index] * c * c;
        });
    } else {
        let [nx, ny, nz] = output.shape();
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let c = c0[[i, j, k]];
                    output[[i, j, k]] = rho0[[i, j, k]] * c * c;
                }
            }
        }
    }
}

pub(super) fn fill_nonlinear_coeff(
    output: &mut Array3<f64>,
    beta: &Array3<f64>,
    rho0: &Array3<f64>,
    c2: &Array3<f64>,
) {
    assert_eq!(
        output.shape(),
        beta.shape(),
        "invariant: FDTD nonlinear coefficient shape matches beta field"
    );
    assert_eq!(
        output.shape(),
        rho0.shape(),
        "invariant: FDTD nonlinear coefficient shape matches density field"
    );
    assert_eq!(
        output.shape(),
        c2.shape(),
        "invariant: FDTD nonlinear coefficient shape matches squared sound-speed field"
    );

    if let (Some(output_values), Some(beta_values), Some(rho_values), Some(c2_values)) = (
        output.as_slice_mut(),
        beta.as_slice(),
        rho0.as_slice(),
        c2.as_slice(),
    ) {
        enumerate_mut_with::<Adaptive, _, _>(output_values, |index, value| {
            *value = beta_values[index] / (rho_values[index] * c2_values[index]);
        });
    } else {
        let [nx, ny, nz] = output.shape();
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    output[[i, j, k]] = beta[[i, j, k]] / (rho0[[i, j, k]] * c2[[i, j, k]]);
                }
            }
        }
    }
}
