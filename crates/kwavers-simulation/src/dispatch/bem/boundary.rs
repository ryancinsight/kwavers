//! Partition the exterior of a structured tetrahedral grid.
use super::{frequency, BemSolver, Complex64, KwaversResult, SimulationRunRequest};
use kwavers_core::error::KwaversError;

/// The mesh constructor requires all extents >= 2. Each (j,k) row
/// contributes either its entire length or precisely its two distinct ends.
/// Rows are disjoint, so B boundary vertices require exactly B lookups.
pub(super) fn assign_boundary(
    req: &SimulationRunRequest<'_>,
    solver: &mut BemSolver,
) -> KwaversResult<()> {
    let count = solver.vertices.len();
    let Some(p0) = &req.grid_source.p0 else {
        solver
            .boundary_manager()
            .add_radiation((0..count).collect());
        return Ok(());
    };
    let grid = req.grid;
    let mut fixed = Vec::new();
    let mut radiation = Vec::new();
    for k in 0..grid.nz {
        for j in 0..grid.ny {
            let face = k == 0 || k == grid.nz - 1 || j == 0 || j == grid.ny - 1;
            let stride = if face { 1 } else { grid.nx - 1 };
            for i in (0..grid.nx).step_by(stride) {
                let index = [i, j, k];
                let global = frequency::vertex(grid, index);
                let local = solver.local_index(global).ok_or_else(|| {
                    KwaversError::InvalidInput(format!("Missing BEM boundary vertex {global}"))
                })?;
                let value = p0[index];
                if value.abs() > 0. {
                    fixed.push((local, Complex64::new(value, 0.)));
                } else {
                    radiation.push(local);
                }
            }
        }
    }
    if fixed.len() + radiation.len() != count {
        return Err(KwaversError::InvalidInput(
            "BEM boundary differs from grid exterior".into(),
        ));
    }
    let manager = solver.boundary_manager();
    if !fixed.is_empty() {
        manager.add_dirichlet(fixed);
    }
    if !radiation.is_empty() {
        manager.add_radiation(radiation);
    }
    Ok(())
}
