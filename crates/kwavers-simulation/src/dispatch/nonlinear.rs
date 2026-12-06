//! Nonlinear acoustic solver dispatch.
//!
//! Routes `SolverType::Nonlinear` to the Westervelt FDTD solver.
//!
//! The Westervelt solver is a second-order-in-time pressure scheme, so the
//! one excitation it takes from a request is the k-Wave initial-value problem
//! `p(0) = p0`, `∂p/∂t(0) = 0` (`source.p0`; Treeby & Cox 2010, JBO 15(2),
//! Sec. 2.4). Time-varying pressure and velocity sources and an initial
//! velocity are refused rather than dropped (#1290).

use crate::dispatch::shared::trim_initial_recorder_sample;
use crate::types::{SimulationRunRequest, SimulationRunResult};
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_solver::forward::nonlinear::westervelt::{
    PropagationDirection, WesterveltFdtd, WesterveltFdtdConfig,
};
use kwavers_source::GridSource;

/// Run a Westervelt nonlinear FDTD simulation.
///
/// Uses the Westervelt FDTD solver for nonlinear acoustic propagation. The
/// grid source's `p0` seeds the pressure field at `t = 0` with zero initial
/// rate of change.
///
/// # Errors
///
/// Returns [`KwaversError::InvalidInput`] when nonlinearity is disabled or
/// `p0` does not match the grid, [`KwaversError::FeatureNotAvailable`] for a
/// time-varying source (`p_mask`/`p_signal`, `u_mask`/`u_signal`, `u_tone`)
/// or an initial velocity `u0`, and propagates a Westervelt update that
/// cannot advance the requested time step.
pub fn run(req: &SimulationRunRequest<'_>) -> KwaversResult<SimulationRunResult> {
    let nl = req.nonlinear.cloned().unwrap_or_default();
    if !nl.enabled {
        return Err(KwaversError::InvalidInput(
            "Nonlinear solver requested but nonlinearity is not enabled in NonlinearConfig".into(),
        ));
    }

    let config = WesterveltFdtdConfig {
        spatial_order: 4,
        enable_absorption: nl.alpha_coeff > 0.0,
        cfl_safety: 0.3,
        artificial_viscosity: 0.0,
        propagation_direction: PropagationDirection::Forward,
    };

    reject_unsupported_excitation(&req.grid_source)?;
    let mut solver = WesterveltFdtd::new(config, req.grid, req.medium);
    if let Some(p0) = req.grid_source.p0.as_ref() {
        let (nx, ny, nz) = req.grid.dimensions();
        if p0.shape() != [nx, ny, nz] {
            return Err(KwaversError::InvalidInput(format!(
                "Westervelt initial pressure p0 has shape {:?}; the grid is {:?}",
                p0.shape(),
                [nx, ny, nz]
            )));
        }
        solver.set_pressure_field(p0.view());
    }

    let n_sensors = 1usize.max(
        req.sensor_mask
            .as_ref()
            .map(|m| m.iter().filter(|&&a| a).count())
            .unwrap_or(0),
    );
    let mut sensor_data = leto::Array2::<f64>::zeros((n_sensors, req.time_steps + 1));

    // Record initial state
    if let Some(ref mask) = req.sensor_mask {
        let p0 = solver.pressure();
        let mut sensor_idx = 0;
        for ([i, j, k], &active) in mask.indexed_iter() {
            if active {
                sensor_data[[sensor_idx, 0]] = p0[[i, j, k]];
                sensor_idx += 1;
            }
        }
    }

    let grid = req.grid;
    for step in 0..req.time_steps {
        let t = (step as f64) * req.dt;
        solver.update(req.medium, grid, &[], t, req.dt)?;

        if let Some(ref mask) = req.sensor_mask {
            let pressure = solver.pressure();
            let mut sensor_idx = 0;
            for ([i, j, k], &active) in mask.indexed_iter() {
                if active {
                    sensor_data[[sensor_idx, step + 1]] = pressure[[i, j, k]];
                    sensor_idx += 1;
                }
            }
        }
    }

    let sensor_data =
        trim_initial_recorder_sample(sensor_data, req.time_steps, req.record_start_index);

    Ok(SimulationRunResult {
        sensor_data,
        stats: None,
        ux_data: None,
        uy_data: None,
        uz_data: None,
        ux_non_staggered_data: None,
        uy_non_staggered_data: None,
        uz_non_staggered_data: None,
        ix_data: None,
        iy_data: None,
        iz_data: None,
        i_avg_x: None,
        i_avg_y: None,
        i_avg_z: None,
        velocity_stats: None,
        full_grid_stats: None,
        thermal_temperature: None,
        thermal_dose: None,
    })
}

/// Refuse every grid-source excitation the Westervelt dispatch cannot apply.
///
/// Before #1290 these were dropped and the run returned zero pressure.
fn reject_unsupported_excitation(gs: &GridSource) -> KwaversResult<()> {
    let unsupported = [
        ("p_mask", gs.p_mask.is_some()),
        ("p_signal", gs.p_signal.is_some()),
        ("u_mask", gs.u_mask.is_some()),
        ("u_signal", gs.u_signal.is_some()),
        ("u_tone", gs.u_tone.is_some()),
        ("u0", gs.u0.is_some()),
    ];
    let named: Vec<&str> = unsupported
        .iter()
        .filter(|(_, set)| *set)
        .map(|&(name, _)| name)
        .collect();
    if named.is_empty() {
        Ok(())
    } else {
        Err(KwaversError::FeatureNotAvailable(format!(
            "SolverType::Nonlinear (Westervelt FDTD) takes only an initial pressure p0; \
             the request also sets {}. Select SolverType::PSTD or SolverType::FDTD with \
             NonlinearConfig enabled for time-varying sources",
            named.join(", ")
        )))
    }
}

#[cfg(test)]
mod tests;
