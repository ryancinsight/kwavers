//! Full simulation pipeline and multi-wavelength simulation tests.

use super::super::core::PhotoacousticSimulator;
use kwavers_core::constants::fundamental::{DENSITY_WATER_NOMINAL, SOUND_SPEED_WATER_SIM};
use kwavers_grid::Grid;
use kwavers_imaging::photoacoustic::{PhotoacousticOpticalProperties, PhotoacousticParameters};
use kwavers_medium::homogeneous::HomogeneousMedium;

#[test]
fn test_simulation() {
    let grid = Grid::new(16, 16, 8, 0.001, 0.001, 0.001).unwrap();
    let medium = HomogeneousMedium::new(
        DENSITY_WATER_NOMINAL,
        SOUND_SPEED_WATER_SIM,
        0.5,
        1.0,
        &grid,
    );
    let parameters = PhotoacousticParameters::default();
    let mut simulator = PhotoacousticSimulator::new(grid, parameters, &medium).unwrap();

    let fluence = simulator.compute_fluence().unwrap();
    let initial_pressure = simulator.compute_initial_pressure(&fluence).unwrap();
    let sim_result = simulator.simulate(&initial_pressure).unwrap();

    assert_eq!(sim_result.pressure_fields.len(), sim_result.time.len());
    assert!(
        sim_result.pressure_fields.len() >= 2,
        "Should have multiple time snapshots"
    );
    assert_eq!(sim_result.reconstructed_image.shape(), [16, 16, 8]);
    assert!(sim_result.snr > 0.0);

    for field in sim_result.pressure_fields.iter() {
        assert_eq!(field.shape(), [16, 16, 8]);
        for &val in field.iter() {
            assert!(val.is_finite(), "Pressure field values must be finite");
        }
    }

    for &val in sim_result.reconstructed_image.iter() {
        assert!(val.is_finite(), "Reconstructed image values must be finite");
    }
}

#[test]
fn test_multi_wavelength_simulation() {
    let grid = Grid::new(8, 8, 4, 0.001, 0.001, 0.001).unwrap();
    let medium = HomogeneousMedium::new(
        DENSITY_WATER_NOMINAL,
        SOUND_SPEED_WATER_SIM,
        0.5,
        1.0,
        &grid,
    );
    let wavelengths = [650.0, 900.0];
    let gruneisen = 0.2;
    let parameters = PhotoacousticParameters {
        wavelengths: wavelengths.to_vec(),
        gruneisen_parameters: vec![gruneisen; wavelengths.len()],
        ..Default::default()
    };

    let simulator = PhotoacousticSimulator::new(grid, parameters, &medium).unwrap();

    let multi_results = simulator.simulate_multi_wavelength().unwrap();
    assert_eq!(multi_results.len(), 2, "Should simulate all wavelengths");

    let center = [4, 4, 2];
    assert_ne!(multi_results[0].0[center], multi_results[1].0[center]);

    let fluence_fields = simulator.compute_multi_wavelength_fluence().unwrap();
    let pressures = simulator
        .compute_multi_wavelength_pressure(&fluence_fields)
        .unwrap();

    for (index, wavelength) in wavelengths.into_iter().enumerate() {
        let (fluence, pressure) = &multi_results[index];
        assert_eq!(fluence, &fluence_fields[index]);
        assert_eq!(pressure.pressure, pressures[index].pressure);
        assert_eq!(fluence.shape(), [8, 8, 4]);
        assert_eq!(pressure.pressure.shape(), [8, 8, 4]);
        assert!(pressure.max_pressure > 0.0);

        // This small phantom contains only the soft-tissue background.
        let absorption = PhotoacousticOpticalProperties::soft_tissue(wavelength)
            .unwrap()
            .absorption_coefficient();
        let expected = gruneisen * absorption * fluence[center];
        assert!((pressure.pressure[center] - expected).abs() <= expected * 1e-12);
    }
}
