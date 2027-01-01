//! BEM solver dispatch.

use kwavers_math::fft::Complex64;
use leto::Array1;
use std::f64::consts::TAU;

mod boundary;
use super::frequency;
use crate::types::{SimulationRunRequest, SimulationRunResult};
use boundary::assign_boundary;
use kwavers_core::error::KwaversResult;
use kwavers_mesh::tetrahedral::TetrahedralMesh;
use kwavers_solver::forward::bem::{BemConfig, BemSolution, BemSolver};

/// Run a boundary-element method simulation for the given request.
///
/// # Errors
///
/// Returns an error when the request cannot be converted into a tetrahedral
/// boundary mesh, the BEM solver cannot be initialized, or the solve and
/// recorder extraction fail.
///
/// # Panics
///
/// Panics if the requested simulation violates an internal solver or field
/// shape invariant during dispatch.
pub fn run(req: &SimulationRunRequest<'_>) -> KwaversResult<SimulationRunResult> {
    let sensors = frequency::sensors(req)?;
    frequency::validate_load(req)?;
    let c_max = kwavers_medium::reference_sound_speed(req.medium, req.grid)?;
    let frequency = req.helmholtz.and_then(|h| h.frequency).ok_or_else(|| {
        kwavers_core::error::KwaversError::InvalidInput(
            "BEM dispatch requires an explicit HelmholtzConfig.frequency; \
             refusing to default acoustic frequency to the sampling rate 1/dt."
                .to_string(),
        )
    })?;
    let wavenumber = TAU * frequency / c_max;

    let mesh = TetrahedralMesh::from_grid_vertices(req.grid)?;
    let config = BemConfig {
        wavenumber,
        sound_speed: c_max,
        frequency,
        tolerance: 5e-4,
        ..BemConfig::default()
    };

    let mut solver = BemSolver::from_mesh(config, &mesh)?;
    assign_boundary(req, &mut solver)?;
    let bemsol: BemSolution = solver.solve(wavenumber, None)?;
    let points: Vec<_> = sensors
        .map(|[i, j, k]| {
            let (x, y, z) = req.grid.indices_to_coordinates(i, j, k);
            [x, y, z]
        })
        .collect();
    if points.is_empty() {
        return Ok(frequency::record(Vec::new()));
    }
    let points = Array1::from_vec(points.len(), points).expect("one point per sensor");
    let scattered = solver.compute_scattered_field(&points, &bemsol)?;
    Ok(frequency::record(
        scattered.iter().map(|v| v.norm()).collect(),
    ))
}
