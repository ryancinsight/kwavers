//! DG solver dispatch.

use std::sync::Arc;

use leto::Array3;

use crate::dispatch::shared::trim_initial_recorder_sample;
use crate::types::{SimulationRunRequest, SimulationRunResult};
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_receiver::recorder::pressure_statistics::SampledStatistics;
use kwavers_solver::forward::pstd::dg::{HybridSpectralDGConfig, HybridSpectralDGSolver};

/// Run a discontinuous Galerkin (hybrid spectral) simulation.
///
/// The current hybrid spectral-DG dispatcher supports homogeneous, lossless,
/// periodic initial-pressure (`p0`) problems only. Unsupported excitations,
/// heterogeneous media, PML boundaries, and absorption are explicitly refused
/// rather than silently dropped (#1294).
///
/// # Errors
///
/// Returns [`KwaversError::FeatureNotAvailable`] when the request specifies
/// unsupported DG features, or propagates an error when a DG time step or
/// result extraction fails.
///
/// # Panics
///
/// Panics if the requested simulation violates an internal solver or field
/// shape invariant during dispatch.
pub fn run(req: &SimulationRunRequest<'_>) -> KwaversResult<SimulationRunResult> {
    reject_unsupported_dg_features(req)?;
    let sensor_mask = req
        .sensor_mask
        .clone()
        .unwrap_or_else(|| Array3::from_elem((req.grid.nx, req.grid.ny, req.grid.nz), false));
    let c = kwavers_medium::reference_sound_speed(req.medium, req.grid)?;
    let config = HybridSpectralDGConfig::default();
    let grid_arc = Arc::new(req.grid.clone());
    let mut solver = HybridSpectralDGSolver::new(config, grid_arc);

    let mut field = req
        .grid_source
        .p0
        .as_ref()
        .map(|a| a.to_contiguous())
        .unwrap_or_else(|| Array3::zeros((req.grid.nx, req.grid.ny, req.grid.nz)));
    let mut output = Array3::<f64>::zeros((req.grid.nx, req.grid.ny, req.grid.nz));

    let sensor_indices: Vec<(usize, usize, usize)> = sensor_mask
        .indexed_iter()
        .filter(|(_, &active)| active)
        .map(|([i, j, k], _)| (i, j, k))
        .collect();
    let n_sensors = sensor_indices.len().max(1);
    let mut sensor_data = leto::Array2::<f64>::zeros((n_sensors, req.time_steps + 1));

    for (idx, &(i, j, k)) in sensor_indices.iter().enumerate() {
        sensor_data[[idx, 0]] = field[[i, j, k]];
    }

    for step in 0..req.time_steps {
        solver.solve_step_into(&field, req.dt, c, &mut output)?;
        for (idx, &(i, j, k)) in sensor_indices.iter().enumerate() {
            sensor_data[[idx, step + 1]] = output[[i, j, k]];
        }
        std::mem::swap(&mut field, &mut output);
    }

    let sensor_data =
        trim_initial_recorder_sample(sensor_data, req.time_steps, req.record_start_index);
    let stats = if !sensor_indices.is_empty() {
        let n_cols = sensor_data.shape()[1];
        Some(SampledStatistics {
            p_max: sensor_data
                .rows()
                .expect("invariant: rank-2 rows")
                .map(|row| row.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b)))
                .collect(),
            p_min: sensor_data
                .rows()
                .expect("invariant: rank-2 rows")
                .map(|row| row.iter().fold(f64::INFINITY, |a, &b| a.min(b)))
                .collect(),
            p_rms: sensor_data
                .rows()
                .expect("invariant: rank-2 rows")
                .map(|row| {
                    let sq: f64 = row.iter().map(|v| v * v).sum();
                    (sq / n_cols as f64).sqrt()
                })
                .collect(),
            p_final: sensor_data
                .rows()
                .expect("invariant: rank-2 rows")
                .map(|row| row[n_cols.saturating_sub(1)])
                .collect(),
        })
    } else {
        None
    };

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
        full_grid_stats: None,
        thermal_temperature: None,
        thermal_dose: None,
    })
}

/// Refuse features that the current homogeneous periodic DG dispatcher cannot apply (#1294).
fn reject_unsupported_dg_features(req: &SimulationRunRequest<'_>) -> KwaversResult<()> {
    let gs = &req.grid_source;
    let mut unsupported = Vec::new();
    if !req.medium.is_homogeneous() {
        unsupported.push("heterogeneous media");
    }
    if req.pml.is_some() {
        unsupported.push("PML boundaries");
    }
    let medium_absorbs = if req.medium.is_homogeneous() {
        let (x, y, z) = req.grid.indices_to_coordinates(0, 0, 0);
        let coefficient = req.medium.alpha_coefficient(x, y, z, req.grid).into_base();
        coefficient > 0.0 || !coefficient.is_finite()
    } else {
        (0..req.grid.nx).any(|i| {
            (0..req.grid.ny).any(|j| {
                (0..req.grid.nz).any(|k| {
                    let (x, y, z) = req.grid.indices_to_coordinates(i, j, k);
                    let coefficient = req.medium.alpha_coefficient(x, y, z, req.grid).into_base();
                    coefficient > 0.0 || !coefficient.is_finite()
                })
            })
        })
    };
    if req.nonlinear.as_ref().is_some_and(|n| n.alpha_coeff > 0.0) || medium_absorbs {
        unsupported.push("absorption");
    }
    if gs.p_mask.is_some() {
        unsupported.push("p_mask");
    }
    if gs.p_signal.is_some() {
        unsupported.push("p_signal");
    }
    if gs.u_mask.is_some() {
        unsupported.push("u_mask");
    }
    if gs.u_signal.is_some() {
        unsupported.push("u_signal");
    }
    if gs.u_tone.is_some() {
        unsupported.push("u_tone");
    }
    if gs.u0.is_some() {
        unsupported.push("u0");
    }
    if gs.dp0dt.is_some() {
        unsupported.push("dp0dt");
    }
    if unsupported.is_empty() {
        Ok(())
    } else {
        Err(KwaversError::FeatureNotAvailable(format!(
            "SolverType::DiscontinuousGalerkin currently supports homogeneous lossless periodic \
             initial-pressure (p0) problems only; the request also sets {}. Select \
             SolverType::PSTD or SolverType::FDTD instead",
            unsupported.join(", ")
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kwavers_grid::Grid;
    use kwavers_medium::HomogeneousMedium;
    use kwavers_solver::config::{FftBackend, SolverType};
    use kwavers_solver::forward::fdtd::config::KSpaceCorrectionMode;
    use kwavers_solver::forward::pstd::config::CompatibilityMode;
    use kwavers_source::GridSource;

    fn make_req<'a>(
        grid: &'a Grid,
        medium: &'a dyn kwavers_medium::Medium,
    ) -> SimulationRunRequest<'a> {
        SimulationRunRequest {
            grid,
            medium,
            time_steps: 1,
            dt: 1e-8,
            solver_type: SolverType::DG,
            fft_backend: FftBackend::default(),
            pml: None,
            helmholtz: None,
            nonlinear: None,
            thermal: None,
            poroelastic: None,
            compatibility_mode: CompatibilityMode::Optimal,
            kspace_correction: KSpaceCorrectionMode::default(),
            axisymmetric: false,
            grid_source: GridSource::default(),
            sensor_mask: None,
            transducer_ordered_indices: None,
            sensor_directivity: None,
            record_modes: Vec::new(),
            record_start_index: 0,
            transducers_for_rs: &[],
            elastic_velocity_source: None,
            elastic_ivp_axis: None,
        }
    }

    #[test]
    fn dg_rejects_absorbing_homogeneous_medium() {
        let grid = Grid::new(4, 4, 4, 1e-3, 1e-3, 1e-3).expect("grid");
        let medium = HomogeneousMedium::new(1000.0, 1500.0, 0.0, 0.0, &grid);
        let req = make_req(&grid, &medium);
        let err = reject_unsupported_dg_features(&req).expect_err("must reject absorption");
        assert!(
            matches!(err, KwaversError::FeatureNotAvailable(ref msg) if msg.contains("absorption")),
            "unexpected error: {err:?}"
        );
    }

    #[test]
    fn dg_accepts_lossless_homogeneous_medium() {
        let grid = Grid::new(4, 4, 4, 1e-3, 1e-3, 1e-3).expect("grid");
        let mut medium = HomogeneousMedium::new(1000.0, 1500.0, 0.0, 0.0, &grid);
        medium
            .set_acoustic_properties(0.0, 1.0, 0.0)
            .expect("zero absorption");
        let req = make_req(&grid, &medium);
        reject_unsupported_dg_features(&req).expect("lossless homogeneous should pass");
    }
}
