//! FDTD solver dispatch.

use crate::dispatch::shared::{
    empty_sensor_record, recording_modes_from_strings, trim_initial_recorder_sample,
};
use crate::types::extract_full_grid_stats;
use crate::types::{SimulationRunRequest, SimulationRunResult};
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_solver::forward::fdtd::config::FdtdConfig;
use kwavers_solver::forward::fdtd::solver::FdtdSolver;
use kwavers_solver::geometry::SolverGeometry;
use kwavers_solver::interface::solver::Solver as SolverTrait;
use kwavers_source::Source as KwaversSource;

/// Run an FDTD simulation for the given request.
///
/// # Errors
///
/// Returns an error when recorder configuration, CPML setup, source
/// registration, or the orchestrated FDTD run fails. An absorbing medium,
/// or a run-level absorption coefficient (`NonlinearConfig::alpha_coeff > 0`,
/// applied uniformly with `alpha_power` as on PSTD), is propagated with the
/// relaxation power-law model (#1293). A request without
/// sensors is not an error: its `sensor_data` has no rows
/// ([`SimulationRunRequest::sensor_mask`]).
pub fn run(
    req: &SimulationRunRequest<'_>,
    sources: Vec<Box<dyn KwaversSource>>,
) -> KwaversResult<SimulationRunResult> {
    let geometry = if req.axisymmetric {
        SolverGeometry::CylindricalAS
    } else {
        SolverGeometry::Cartesian3D
    };

    let config = FdtdConfig {
        absorption: absorption::fdtd_absorption(req),
        dt: req.dt,
        nt: req.time_steps,
        spatial_order: 4,
        staggered_grid: true,
        cfl_factor: 0.3,
        subgridding: false,
        subgrid_factor: 2,
        enable_gpu_acceleration: false,
        enable_nonlinear: req.nonlinear.is_some_and(|n| n.enabled),
        kspace_correction: req.kspace_correction.clone(),
        sensor_mask: if req.transducer_ordered_indices.is_some() {
            None
        } else {
            req.sensor_mask.clone()
        },
        geometry,
        ..Default::default()
    };

    let modes = recording_modes_from_strings(&req.record_modes);
    let mut solver = FdtdSolver::new_with_recording(
        config,
        req.grid,
        req.medium,
        req.grid_source.clone(),
        req.transducer_ordered_indices.as_deref(),
        &modes,
    )?;

    let pml = req.pml.cloned().unwrap_or_default();
    let cpml = pml.acoustic_cpml([req.grid.nx, req.grid.ny, req.grid.nz])?;
    if let Some(cpml_config) = cpml {
        // The solver's c_ref (default max(c0)), the speed PSTD's C-PML uses (#1865).
        let c_ref = solver.reference_sound_speed();
        solver.enable_cpml(cpml_config, req.dt, c_ref)?;
    }

    for source in sources {
        SolverTrait::add_source(&mut solver, source)?;
    }

    solver
        .sensor_recorder
        .set_record_start_index(req.record_start_index.max(1).min(req.time_steps));

    let recorded = solver.run_orchestrated(req.time_steps)?;

    let stats = solver.sensor_recorder.extract_all_stats();
    let sensor_data = match recorded {
        Some(full_data) => {
            trim_initial_recorder_sample(full_data, req.time_steps, req.record_start_index)
        }
        // No sensor was requested: the record has no rows, as the PSTD
        // dispatches return it.
        None if solver.sensor_recorder.sensor_indices().is_empty() => {
            empty_sensor_record(req.time_steps, req.record_start_index)
        }
        None => {
            return Err(KwaversError::Io(std::io::Error::other(
                "No sensor data recorded",
            )))
        }
    };
    let full_grid_stats = extract_full_grid_stats(&solver.sensor_recorder);

    Ok(SimulationRunResult {
        sensor_data,
        stats,
        ux_data: None,
        uy_data: None,
        uz_data: None,
        ix_data: None,
        iy_data: None,
        iz_data: None,
        i_avg_x: None,
        i_avg_y: None,
        i_avg_z: None,
        velocity_stats: None,
        full_grid_stats,
        thermal_temperature: None,
        thermal_dose: None,
    })
}

mod absorption;

#[cfg(test)]
mod tests;
