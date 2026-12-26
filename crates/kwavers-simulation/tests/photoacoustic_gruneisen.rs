//! Public pressure API regressions for the wavelength-independent medium coefficient.

use kwavers_core::error::{KwaversError, ValidationError};
use kwavers_grid::Grid;
use kwavers_medium::homogeneous::HomogeneousMedium;
use kwavers_simulation::modalities::photoacoustic::{
    acoustics, OpticalPropertyData, PhotoacousticParameters, PhotoacousticSimulator,
};
use leto::Array3;

fn grid() -> Grid {
    Grid::new(8, 8, 4, 0.001, 0.001, 0.001).unwrap()
}

#[test]
fn simulator_paths_agree_for_singleton_gamma_and_spectral_optics() {
    let grid = grid();
    let medium = HomogeneousMedium::new(1000.0, 1500.0, 0.5, 1.0, &grid);
    let simulator = PhotoacousticSimulator::new(
        grid,
        PhotoacousticParameters {
            wavelengths: vec![650.0, 900.0],
            gruneisen_parameters: vec![0.22],
            ..Default::default()
        },
        &medium,
    )
    .unwrap();

    // The background model gives 0.75 and 1.0 cm⁻¹ at 650 and 900 nm.
    // With μₐ in m⁻¹ and Φ in J/m², Γ μₐ Φ is 66 and 110 Pa.
    let supplied = [
        Array3::from_elem([8, 8, 4], 4.0),
        Array3::from_elem([8, 8, 4], 5.0),
    ];
    let single = simulator.compute_initial_pressure(&supplied[0]).unwrap();
    let direct = simulator
        .compute_multi_wavelength_pressure(&supplied)
        .unwrap();
    assert_eq!(single.pressure, direct[0].pressure);
    assert_eq!(single.max_pressure, direct[0].max_pressure);
    assert_eq!(direct.len(), 2);
    for (field, expected) in direct.iter().zip([66.0, 110.0]) {
        for &value in field.pressure.iter() {
            assert!((value - expected).abs() <= 1e-12);
        }
        assert!((field.max_pressure - expected).abs() <= 1e-12);
    }

    let full = simulator.simulate_multi_wavelength().unwrap();
    let fields = simulator.compute_multi_wavelength_fluence().unwrap();
    let direct = simulator
        .compute_multi_wavelength_pressure(&fields)
        .unwrap();
    assert_eq!(full.len(), 2);
    assert_ne!(fields[0][[4, 4, 2]], fields[1][[4, 4, 2]]);
    for (index, absorption) in [75.0, 100.0].into_iter().enumerate() {
        let (fluence, pressure) = &full[index];
        assert_eq!(fluence, &fields[index]);
        assert_eq!(pressure.pressure, direct[index].pressure);
        assert_eq!(pressure.max_pressure, direct[index].max_pressure);
        for (&value, &phi) in pressure.pressure.iter().zip(fluence.iter()) {
            let expected = 0.22 * absorption * phi;
            assert!((value - expected).abs() <= 1e-12 * expected.abs().max(1.0));
        }
    }
    assert!(simulator.validate_analytical().unwrap() <= 1e-12);
}

#[test]
fn free_pressure_api_preserves_medium_coefficient() {
    let grid = grid();
    let properties = Array3::from_elem(
        [8, 8, 4],
        OpticalPropertyData::new(100.0, 150.0, 0.9, 1.4).unwrap(),
    );
    let fluences = [
        Array3::from_elem([8, 8, 4], 1000.0),
        Array3::from_elem([8, 8, 4], 2000.0),
    ];
    for (gamma, expected) in [
        (vec![0.15], [15_000.0, 30_000.0]),
        (vec![0.15, 0.15], [15_000.0, 30_000.0]),
        (vec![], [12_000.0, 24_000.0]),
        (vec![0.0], [0.0, 0.0]),
    ] {
        let fields = acoustics::compute_multi_wavelength_pressure(
            &grid,
            &properties,
            &fluences,
            &gamma,
            &[532.0, 950.0],
        )
        .unwrap();
        assert_eq!(fields.len(), 2);
        for (index, (field, expected)) in fields.iter().zip(expected).enumerate() {
            assert!((field.max_pressure - expected).abs() <= 1e-9);
            assert_eq!(field.fluence, fluences[index]);
            let single = acoustics::compute_initial_pressure(
                &grid,
                &properties,
                &fluences[index],
                &gamma,
                &[532.0, 950.0][index..=index],
            )
            .unwrap();
            assert_eq!(single.pressure, field.pressure);
            for &value in field.pressure.iter() {
                assert!((value - expected).abs() <= 1e-9);
            }
        }
    }
}

fn assert_gamma_rejected(error: KwaversError) {
    assert!(matches!(
        error,
        KwaversError::Validation(ValidationError::InvalidParameter { parameter, reason })
            if parameter == "gruneisen_parameters" && reason.contains("medium coefficient")
    ));
}

#[test]
fn conflicting_and_nonfinite_gamma_rejected_at_public_boundaries() {
    let grid = grid();
    let medium = HomogeneousMedium::new(1000.0, 1500.0, 0.5, 1.0, &grid);
    let properties = Array3::from_elem([8, 8, 4], OpticalPropertyData::soft_tissue());
    let fluence = Array3::from_elem([8, 8, 4], 1000.0);
    for gamma in [
        vec![0.15, 0.06],
        vec![0.15, 0.12, 0.10, 0.08, 0.06],
        vec![f64::NAN],
        vec![0.15, f64::NAN],
        vec![f64::INFINITY],
        vec![f64::NEG_INFINITY],
        vec![-0.1],
    ] {
        let err = PhotoacousticSimulator::new(
            grid.clone(),
            PhotoacousticParameters {
                gruneisen_parameters: gamma.clone(),
                ..Default::default()
            },
            &medium,
        )
        .unwrap_err();
        assert_gamma_rejected(err);
        assert_gamma_rejected(
            acoustics::compute_initial_pressure(&grid, &properties, &fluence, &gamma, &[650.0])
                .unwrap_err(),
        );
        assert_gamma_rejected(
            acoustics::compute_multi_wavelength_pressure(&grid, &properties, &[], &gamma, &[])
                .unwrap_err(),
        );
    }
}

#[test]
fn invalid_fluence_and_shape_fail_without_panicking() {
    let grid = grid();
    let properties = Array3::from_elem([8, 8, 4], OpticalPropertyData::soft_tissue());
    for invalid in [-1.0, f64::NAN, f64::INFINITY] {
        let fluence = Array3::from_elem([8, 8, 4], invalid);
        let err =
            acoustics::compute_initial_pressure(&grid, &properties, &fluence, &[0.15], &[650.0])
                .unwrap_err();
        assert!(matches!(
            err,
            KwaversError::InvalidInput(message) if message.contains("finite and nonnegative")
        ));
    }
    let wrong_shape = Array3::zeros([4, 4, 4]);
    let err =
        acoustics::compute_initial_pressure(&grid, &properties, &wrong_shape, &[0.15], &[650.0])
            .unwrap_err();
    assert!(matches!(
        err,
        KwaversError::InvalidInput(message) if message.contains("grid shape")
    ));
}

#[test]
fn owning_typed_spectral_output_matches_legacy_and_moves_fluence_buffer() {
    use aequitas::systems::si::{
        quantities::{EnergyPerArea, Length},
        units::Nanometer,
    };
    use kwavers_simulation::modalities::photoacoustic::TypedPhotoacousticParameters;

    let grid = grid();
    let medium = HomogeneousMedium::new(1000.0, 1500.0, 0.5, 1.0, &grid);
    let parameters = TypedPhotoacousticParameters::try_from(PhotoacousticParameters {
        wavelengths: vec![650.0, 900.0],
        gruneisen_parameters: vec![0.22],
        ..Default::default()
    })
    .unwrap();
    let simulator = PhotoacousticSimulator::new_typed(grid, parameters, &medium).unwrap();

    assert!((simulator.parameters().wavelengths[0].in_unit::<Nanometer>() - 650.0).abs() <= 1e-12);
    assert_eq!(simulator.parameters().gruneisen.into_base(), 0.22);
    let typed_fluence = EnergyPerArea::from_base(Array3::from_elem([8, 8, 4], 4.0));
    let original = std::ptr::from_ref(&typed_fluence.as_base()[[0, 0, 0]]);
    let result = simulator
        .compute_initial_pressure_typed(typed_fluence)
        .unwrap();
    assert_eq!(
        original,
        std::ptr::from_ref(&result.fluence.as_base()[[0, 0, 0]])
    );
    assert!((result.max_pressure.into_base() - 66.0).abs() <= 1e-12);

    let typed = simulator.simulate_multi_wavelength_typed().unwrap();
    let legacy = simulator.simulate_multi_wavelength().unwrap();
    let supplied = simulator.compute_multi_wavelength_fluence_typed().unwrap();
    let original = std::ptr::from_ref(&supplied[1].as_base()[[0, 0, 0]]);
    let direct = simulator
        .compute_multi_wavelength_pressure_typed(supplied)
        .unwrap();
    assert_eq!(
        original,
        std::ptr::from_ref(&direct[1].fluence.as_base()[[0, 0, 0]])
    );
    assert_eq!(typed[1].pressure, direct[1].pressure);
    let error = simulator
        .compute_multi_wavelength_pressure_typed(Vec::new())
        .unwrap_err();
    assert!(matches!(
        error,
        KwaversError::InvalidInput(message) if message.contains("wavelength count")
    ));
    assert_eq!(typed.len(), 2);
    assert_eq!(legacy.len(), 2);
    for (typed_result, (fluence, legacy_result)) in typed.iter().zip(&legacy) {
        assert_eq!(typed_result.fluence.as_base(), fluence);
        assert_eq!(typed_result.pressure.as_base(), &legacy_result.pressure);
        assert_eq!(
            typed_result.max_pressure.into_base(),
            legacy_result.max_pressure
        );
    }
    let expected = simulator
        .compute_fluence_at_typed_wavelength(Length::from_unit::<Nanometer>(900.0))
        .unwrap();
    assert_eq!(typed[1].fluence, expected);
}

#[test]
fn typed_pressure_uses_si_absorption_in_reversed_spectral_order() {
    use aequitas::systems::si::quantities::EnergyPerArea;
    use kwavers_simulation::modalities::photoacoustic::TypedPhotoacousticParameters;

    let grid = grid();
    let medium = HomogeneousMedium::new(1000.0, 1500.0, 0.5, 1.0, &grid);
    let parameters = TypedPhotoacousticParameters::try_from(PhotoacousticParameters {
        wavelengths: vec![900.0, 650.0],
        gruneisen_parameters: vec![0.22],
        ..Default::default()
    })
    .unwrap();
    let simulator = PhotoacousticSimulator::new_typed(grid, parameters, &medium).unwrap();

    // Hold fluence fixed to isolate wavelength selection. Converting 4 J/m^2
    // to 0.0004 J/cm^2 gives 0.0004 and 0.0003 J/cm^3 after multiplying
    // by 1 and 0.75 cm^-1. These are 400 and 300 J/m^3 before Gamma.
    let uniform = || EnergyPerArea::from_base(Array3::from_elem([8, 8, 4], 4.0));
    let fields = simulator
        .compute_multi_wavelength_pressure_typed(vec![uniform(), uniform()])
        .unwrap();
    assert_eq!(fields.len(), 2);
    for (field, expected_pa) in fields.iter().zip([88.0, 66.0]) {
        assert_eq!(field.pressure.as_base().shape(), [8, 8, 4]);
        for &value in field.pressure.as_base().iter() {
            assert!((value - expected_pa).abs() <= 1e-12);
        }
        assert!((field.max_pressure.into_base() - expected_pa).abs() <= 1e-12);
    }
}

#[test]
fn typed_propagation_matches_legacy_pressure_snapshots() {
    use aequitas::systems::si::quantities::{Dimensionless, Pressure, Velocity};
    use kwavers_simulation::modalities::photoacoustic::InitialPressure;

    let grid = grid();
    let mut pressure = Array3::zeros([8, 8, 4]);
    pressure[[4, 4, 2]] = 15_000.0;
    let initial = InitialPressure {
        pressure,
        max_pressure: 15_000.0,
        fluence: Array3::zeros([8, 8, 4]),
    };
    let legacy = acoustics::propagate_acoustic_wave(&grid, &initial, 1500.0, 0.3, 10, 2).unwrap();
    let typed = acoustics::propagate_acoustic_wave_typed(
        &grid,
        initial.pressure_quantity(),
        Velocity::from_base(1500.0),
        Dimensionless::from_base(0.3),
        10,
        2,
    )
    .unwrap();
    assert_eq!(typed, legacy);
    assert_eq!(typed.0.len(), 6);
    assert_eq!(typed.0[0][[4, 4, 2]], 15_000.0);

    let wrong_shape = Array3::zeros([4, 4, 4]);
    let err = acoustics::propagate_acoustic_wave_typed(
        &grid,
        Pressure::from_base(&wrong_shape),
        Velocity::from_base(1500.0),
        Dimensionless::from_base(0.3),
        10,
        2,
    )
    .unwrap_err();
    assert!(matches!(
        err,
        KwaversError::InvalidInput(message) if message.contains("shape")
    ));
}
