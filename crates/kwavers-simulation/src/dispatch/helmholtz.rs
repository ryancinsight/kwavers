//! Helmholtz FEM solver dispatch.

use kwavers_math::fft::Complex64;

use std::f64::consts::TAU;

use super::frequency;
use crate::dispatch::shared::validate_frequency_sampling;
use crate::types::{SimulationRunRequest, SimulationRunResult};
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_solver::forward::helmholtz::fem::{
    FemHelmholtzConfig, FemHelmholtzSolver, FemPreconditionerType,
};

/// Run a frequency-domain Helmholtz FEM simulation for the given request.
///
/// # Errors
///
/// Returns an error when the drive frequency is missing or invalid, the grid
/// under-resolves the wavelength, or the FEM simulation cannot complete.
///
/// # Panics
///
/// Panics if the requested simulation violates an internal solver or field
/// shape invariant during dispatch.
pub fn run(req: &SimulationRunRequest<'_>) -> KwaversResult<SimulationRunResult> {
    let sensors = frequency::sensors(req)?;
    frequency::validate_load(req)?;
    let c_max = kwavers_medium::reference_sound_speed(req.medium, req.grid)?;
    let frequency = req
        .helmholtz
        .and_then(|config| config.frequency)
        .ok_or_else(|| {
            KwaversError::InvalidInput("Helmholtz requires an explicit drive frequency".into())
        })?;
    let max_spacing = req.grid.dx.max(req.grid.dy).max(req.grid.dz);
    // Minimum sampling floor for this linear-tetrahedron dispatch.
    validate_frequency_sampling("Helmholtz", frequency, c_max, max_spacing, 6.0)?;
    let wavenumber = TAU * frequency / c_max;

    let config = FemHelmholtzConfig {
        wavenumber,
        tolerance: 5e-4,
        max_iterations: 5000,
        preconditioner: FemPreconditionerType::Diagonal,
        ..FemHelmholtzConfig::default()
    };

    let mut solver = FemHelmholtzSolver::from_grid(config, req.grid)?;
    solver.assemble_system(req.medium)?;

    // Source injection from p0
    if let Some(ref p0) = req.grid_source.p0 {
        for ([i, j, k], &val) in p0.indexed_iter() {
            if val.abs() > 0.0 {
                let node_idx = frequency::vertex(req.grid, [i, j, k]);
                solver.add_nodal_load(node_idx, Complex64::new(val, 0.0))?;
            }
        }
    }

    solver.solve_system()?;

    Ok(frequency::record(
        sensors
            .map(|index| solver.solution()[frequency::vertex(req.grid, index)].norm())
            .collect(),
    ))
}
