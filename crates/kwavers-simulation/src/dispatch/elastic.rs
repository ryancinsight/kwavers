//! Elastic wave solver dispatch.

use crate::dispatch::shared::trim_initial_recorder_sample;
use crate::types::{SimulationRunRequest, SimulationRunResult};
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_solver::forward::elastic::swe::{
    ElasticWaveConfig, ElasticWaveField, ElasticWaveSolver,
};

/// Run an elastic-wave simulation.
///
/// # Errors
///
/// Returns an error when the initial displacement shape is invalid, the
/// elastic solver cannot be constructed, or propagation and recording fail.
pub fn run(req: &SimulationRunRequest<'_>) -> KwaversResult<SimulationRunResult> {
    let (nx, ny, nz) = req.grid.dimensions();
    let u0_opt = match &req.grid_source.p0 {
        Some(u0) => {
            if u0.shape() != [nx, ny, nz] {
                return Err(KwaversError::InvalidInput(
                    "Elastic initial displacement shape mismatch".into(),
                ));
            }
            Some(u0)
        }
        None => None,
    };

    let sensor_mask = req.sensor_mask.clone();
    let pml_thickness = req.pml.map(|p| p.size.unwrap_or(10)).unwrap_or(10);
    // The solver plans `steps_covering(duration, dt)` steps, which is exactly
    // `time_steps` for this duration (#1291).
    let duration = req.dt * (req.time_steps as f64);
    let config = ElasticWaveConfig {
        time_step: req.dt,
        simulation_time: duration,
        pml_thickness,
        save_every: 1,
        sensor_mask,
        ..ElasticWaveConfig::default()
    };

    let mut solver = ElasticWaveSolver::new(req.grid, req.medium, config)?;
    let mut initial_field = ElasticWaveField::new(nx, ny, nz);
    if let Some(u0) = u0_opt {
        initial_field.uz.assign(u0);
    }

    let _final_field = solver.propagate(&initial_field, duration, None)?;

    // The solver records after each step, so the record has `time_steps`
    // columns; `record_start_index` drops its leading samples as it does for
    // every other time-domain dispatch (#1291).
    let trim = |data: leto::Array2<f64>| {
        trim_initial_recorder_sample(data, req.time_steps, req.record_start_index)
    };
    let sensor_data = solver
        .extract_recorded_data()
        .map_or_else(|| leto::Array2::zeros((1, 0)), trim);
    let (ux_data, uy_data, uz_data) = solver.extract_recorded_velocity_components();
    let ux_data = ux_data.map(trim);
    let uy_data = uy_data.map(trim);
    let uz_data = uz_data.map(trim);

    Ok(SimulationRunResult {
        sensor_data,
        stats: None,
        ux_data,
        uy_data,
        uz_data,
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

#[cfg(test)]
mod tests;
