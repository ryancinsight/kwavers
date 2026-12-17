//! Contract of `PSTDSolver::assign_acoustic_state`.

use crate::forward::pstd::config::PSTDConfig;
use crate::forward::pstd::PSTDSolver;
use kwavers_core::constants::fundamental::{DENSITY_WATER_NOMINAL, SOUND_SPEED_WATER_SIM};
use kwavers_grid::Grid;
use kwavers_medium::HomogeneousMedium;
use kwavers_source::GridSource;
use leto::Array3;

fn solver() -> PSTDSolver {
    let grid = Grid::new(8, 8, 8, 1.0e-3, 1.0e-3, 1.0e-3).unwrap();
    let medium =
        HomogeneousMedium::from_minimal(DENSITY_WATER_NOMINAL, SOUND_SPEED_WATER_SIM, &grid);
    PSTDSolver::new(PSTDConfig::default(), grid, &medium, GridSource::default()).unwrap()
}

#[test]
fn assigned_pressure_is_carried_by_the_split_densities() {
    let mut solver = solver();
    let mut p = Array3::<f64>::zeros([8, 8, 8]);
    p[[4, 4, 4]] = 1.0e3;
    p[[2, 5, 3]] = -4.0e2;
    let u = Array3::<f64>::zeros([8, 8, 8]);
    solver
        .assign_acoustic_state(p.view(), [u.view(), u.view(), u.view()])
        .unwrap();

    // k-Wave's 3-D split: ρx = ρy = ρz = p/(3c²), so c²·Σρ returns p.
    let c2 = SOUND_SPEED_WATER_SIM * SOUND_SPEED_WATER_SIM;
    for (idx, &expected) in p.indexed_iter() {
        let share = solver.rhox[idx];
        assert_eq!(share, solver.rhoy[idx]);
        assert_eq!(share, solver.rhoz[idx]);
        let eos = c2 * (solver.rhox[idx] + solver.rhoy[idx] + solver.rhoz[idx]);
        assert!((eos - expected).abs() <= 1.0e-9 * expected.abs().max(1.0));
    }
    assert_eq!(solver.fields.p, p);
}

#[test]
fn reassigning_the_own_state_keeps_the_directional_split() {
    let mut solver = solver();
    solver.rhox[[3, 3, 3]] = 2.0e-4;
    solver.rhoy[[3, 3, 3]] = -1.0e-4;
    let c2 = SOUND_SPEED_WATER_SIM * SOUND_SPEED_WATER_SIM;
    solver.fields.p[[3, 3, 3]] = c2 * 1.0e-4;
    let (rhox, rhoy, rhoz) = (
        solver.rhox.clone(),
        solver.rhoy.clone(),
        solver.rhoz.clone(),
    );
    let own = solver.fields.clone();
    solver
        .assign_acoustic_state(own.p.view(), [own.ux.view(), own.uy.view(), own.uz.view()])
        .unwrap();
    assert_eq!(solver.rhox, rhox);
    assert_eq!(solver.rhoy, rhoy);
    assert_eq!(solver.rhoz, rhoz);
}
