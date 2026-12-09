//! Initial pressure computation and spherical spreading correction tests.

use super::super::core::PhotoacousticSimulator;
use kwavers_core::constants::fundamental::{DENSITY_WATER_NOMINAL, SOUND_SPEED_WATER_SIM};
use kwavers_grid::Grid;
use kwavers_medium::homogeneous::HomogeneousMedium;
use leto::Array3;

#[test]
fn test_initial_pressure_computation() {
    let grid = Grid::new(16, 16, 8, 0.001, 0.001, 0.001).unwrap();
    let medium = HomogeneousMedium::new(
        DENSITY_WATER_NOMINAL,
        SOUND_SPEED_WATER_SIM,
        0.5,
        1.0,
        &grid,
    );
    let parameters = kwavers_imaging::photoacoustic::PhotoacousticParameters::default();
    let simulator = PhotoacousticSimulator::new(grid, parameters, &medium).unwrap();

    let fluence = simulator.compute_fluence().unwrap();
    let pressure_data = simulator.compute_initial_pressure(&fluence).unwrap();
    assert_eq!(pressure_data.pressure.shape(), [16, 16, 8]);
    assert!(pressure_data.max_pressure > 0.0);

    for &val in pressure_data.pressure.iter() {
        assert!(val >= 0.0, "Pressure must be non-negative");
        assert!(val.is_finite(), "Pressure must be finite");
    }
}

#[test]
fn test_single_snapshot_rejected() {
    let grid = Grid::new(16, 16, 8, 0.001, 0.001, 0.001).unwrap();
    let medium = HomogeneousMedium::new(
        DENSITY_WATER_NOMINAL,
        SOUND_SPEED_WATER_SIM,
        0.5,
        1.0,
        &grid,
    );
    let parameters = kwavers_imaging::photoacoustic::PhotoacousticParameters::default();
    let simulator = PhotoacousticSimulator::new(grid, parameters, &medium).unwrap();

    let mut pressure_fields = vec![Array3::<f64>::zeros([16, 16, 8])];
    pressure_fields[0].fill(1.0);
    let time_points = vec![0.0];

    assert!(simulator
        .time_reversal_reconstruction(&pressure_fields, &time_points)
        .is_err());
}
