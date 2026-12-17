//! One material identity for every FDTD coefficient (#1761).
//!
//! The issue's fixture: 12 × 5 × 5, 1 mm, second order, 100 ns, 1000 kg/m³,
//! 1500 m/s, zero velocity and a 1 Pa plane at `x = 5`. One leapfrog step of
//! `u = −(dt/ρ)·∂p`, `p ← p − dt·ρc²·∇·u` gives at the plane, independently
//! of the solver,
//!
//! - collocated (`∂ = (p[i+1] − p[i−1])/2dx`): `1 − (c·dt/dx)²/2 = 0.98875`;
//! - staggered (`∂ = (p[i+1] − p[i])/dx`): `1 − 2·(c·dt/dx)² = 0.955`.
//!
//! The velocity updates read `ρ₀` from the solver's material fields while the
//! pressure modulus `ρ₀c₀²` is built at construction. Editing the public
//! `rho0` to 0.1 kg/m³ used to give −111.5 Pa on the collocated path; the
//! field is now crate-private (a `compile_fail` doctest on
//! `GenericFdtdSolver::materials` pins that), so the one sampled medium
//! drives every coefficient.

use crate::forward::fdtd::config::FdtdConfig;
use crate::forward::fdtd::solver::FdtdSolver;
use kwavers_grid::Grid;
use kwavers_medium::HomogeneousMedium;
use kwavers_source::GridSource;

const DX: f64 = 1.0e-3;
const DT: f64 = 1.0e-7;
const RHO: f64 = 1000.0;
const C: f64 = 1500.0;

fn plane_solver(staggered_grid: bool) -> FdtdSolver {
    let grid = Grid::new(12, 5, 5, DX, DX, DX).unwrap();
    let medium = HomogeneousMedium::new(RHO, C, 0.0, 0.0, &grid);
    let config = FdtdConfig {
        spatial_order: 2,
        staggered_grid,
        dt: DT,
        nt: 2,
        ..Default::default()
    };
    let mut solver = FdtdSolver::new(config, &grid, &medium, GridSource::new_empty()).unwrap();
    for j in 0..5 {
        for k in 0..5 {
            solver.fields.p[[5, j, k]] = 1.0;
        }
    }
    solver
}

#[test]
fn collocated_and_staggered_steps_use_the_sampled_medium() {
    let courant_sq = (C * DT / DX).powi(2);
    for (staggered, expected) in [
        (false, 1.0 - 0.5 * courant_sq),
        (true, 1.0 - 2.0 * courant_sq),
    ] {
        let mut solver = plane_solver(staggered);
        // The read-only view is the sampled medium.
        assert!(solver.materials().rho0.iter().all(|&rho| rho == RHO));
        assert!(solver.materials().c0.iter().all(|&c| c == C));
        solver.step_forward().unwrap();
        let p = solver.fields.p[[5, 2, 2]];
        assert!(
            (p - expected).abs() < 1e-12,
            "staggered={staggered}: p = {p}, expected {expected}"
        );
    }
    assert!((1.0 - 0.5 * courant_sq - 0.98875).abs() < 1e-12);
}
