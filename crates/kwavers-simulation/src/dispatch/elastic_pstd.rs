//! Elastic PSTD solver dispatch.

use crate::dispatch::shared::trim_initial_recorder_sample;
use crate::types::{SimulationRunRequest, SimulationRunResult};
use kwavers_core::error::KwaversResult;
use kwavers_solver::forward::pstd::extensions::{ElasticPstdMedium, ElasticPstdOrchestrator};

/// Run an elastic pseudo-spectral time-domain simulation.
///
/// # Errors
///
/// Returns an error when the PSTD orchestrator cannot be initialized or the
/// requested propagation, PML configuration, or recording operation fails.
pub fn run(req: &SimulationRunRequest<'_>) -> KwaversResult<SimulationRunResult> {
    let lame_lambda = req.medium.lame_lambda_array();
    let lame_mu = req.medium.lame_mu_array();
    let density = req.medium.density_array().to_contiguous();

    // Maximum P-wave speed c_p = sqrt((λ+2μ)/ρ), used to size the PML σ_max.
    let c_max = lame_lambda
        .iter()
        .zip(lame_mu.iter())
        .zip(density.iter())
        .map(|((&l, &m), &r)| {
            if r > 0.0 {
                ((l + 2.0 * m) / r).sqrt()
            } else {
                0.0
            }
        })
        .fold(0.0_f64, f64::max);

    let pstd_medium = ElasticPstdMedium {
        lame_lambda,
        lame_mu,
        density,
    };
    let mut orch = ElasticPstdOrchestrator::new(req.grid, pstd_medium, req.dt)?;

    // Honor the requested PML so transient / IVP runs absorb outgoing (and the
    // IVP's counter-propagating) waves instead of wrapping around the periodic
    // FFT grid. Uses the exponential PML in the standard leapfrog path (which
    // reads the IVP-seeded real-space stress); split-field PML maintains its
    // own sub-fields and would bypass the seed.
    if let Some(pml) = req.pml {
        let (nx, ny, nz) = req.grid.dimensions();
        let (tx, ty, tz) = pml.size_xyz.unwrap_or_else(|| {
            let s = pml.size.unwrap_or(20);
            (s, s, if nz == 1 { 0 } else { s })
        });
        let _ = (nx, ny);
        if (tx | ty | tz) != 0 && c_max > 0.0 {
            orch.set_pml((tx, ty, tz), c_max, 1e-4);
        }
    }

    // Initial-value problem: seed the initial stress from an initial
    // displacement field (e.g. an SH plane-wave packet) when provided.
    if let (Some(axis), Some(u0)) = (req.elastic_ivp_axis, req.grid_source.p0.as_ref()) {
        orch.seed_initial_displacement(u0, axis);
    }

    let recorded = orch.propagate(
        req.time_steps,
        req.elastic_velocity_source.as_ref(),
        req.sensor_mask.as_ref(),
    )?;

    // The orchestrator records after each step (`time_steps` columns);
    // `record_start_index` drops leading samples as in every other
    // time-domain dispatch (#1291).
    let trim = |data: leto::Array2<f64>| {
        trim_initial_recorder_sample(data, req.time_steps, req.record_start_index)
    };
    let ux_data = recorded.vx.map(trim);
    let uy_data = recorded.vy.map(trim);
    let uz_data = recorded.vz.map(trim);
    let sensor_data = uz_data
        .clone()
        .unwrap_or_else(|| leto::Array2::zeros((1, 0)));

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
