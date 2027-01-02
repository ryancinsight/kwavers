//! Public acquisition and field boundary regressions.

use aequitas::systems::si::{
    quantities::{
        Dimensionless, EnergyPerArea, Length, MassDensity, SpecificHeatCapacity,
        ThermalConductivity, Time, Velocity,
    },
    units::Nanometer,
};
use hyperion::quantity::EnergyFluence;
use kwavers_core::error::{KwaversError, ValidationError};
use kwavers_grid::{Grid, GridDimensions};
use kwavers_imaging::photoacoustic::{
    IlluminationGeometry, InitialPressure, MonteCarloModelConfig, OpticalModel,
    PhotoacousticAcousticConfig, PhotoacousticScenario, PhotoacousticSolverConfig,
    ThermoelasticProperties,
};
use kwavers_medium::{optical_map::OpticalPropertyMap, properties::OpticalPropertyData};
use leto::Array3;

fn config() -> PhotoacousticSolverConfig {
    PhotoacousticSolverConfig {
        optical_model: OpticalModel::Diffusion,
        illumination: IlluminationGeometry::IsotropicPoint {
            origin: [Length::from_base(0.0); 3],
        },
        pulse_duration: Time::from_base(5e-9),
        incident_fluence: EnergyFluence::new(EnergyPerArea::from_base(200.0)).unwrap(),
        acoustic: PhotoacousticAcousticConfig {
            speed_of_sound: Velocity::from_base(1500.0),
            cfl_factor: Dimensionless::from_base(0.3),
            num_time_steps: 100,
            snapshot_interval: 10,
        },
        thermoelastic: ThermoelasticProperties {
            density: MassDensity::from_base(1000.0),
            sound_speed: Velocity::from_base(1500.0),
            specific_heat: SpecificHeatCapacity::from_base(4000.0),
            thermal_conductivity: ThermalConductivity::from_base(0.6),
        },
        monte_carlo: MonteCarloModelConfig::default(),
    }
}

#[test]
fn acquisition_retains_quantities_and_sensor_geometry() {
    let grid = Grid::new(8, 8, 4, 0.001, 0.001, 0.001).unwrap();
    let map = OpticalPropertyMap::homogeneous(
        &OpticalPropertyData::soft_tissue(),
        GridDimensions::from_grid(&grid),
    );
    let sensor = [Length::from_base(0.001); 3];
    let scenario = PhotoacousticScenario::new_typed(
        grid,
        Length::from_unit::<Nanometer>(750.0),
        map,
        config(),
        vec![sensor],
    )
    .unwrap();
    let execution = scenario.execution_config();
    assert_eq!(execution.wavelength, scenario.wavelength);
    assert!((execution.wavelength.into_base() - 750e-9).abs() <= 1e-18);
    assert_eq!(
        execution
            .solver
            .incident_fluence
            .into_quantity()
            .into_base(),
        200.0
    );
    assert_eq!(execution.solver.pulse_duration.into_base(), 5e-9);
    assert_eq!(execution.reconstruction.sensor_positions, vec![sensor]);
    assert_eq!(execution.reconstruction.sound_speed.into_base(), 1500.0);
}

#[test]
fn invalid_wavelength_and_map_geometry_are_rejected() {
    let grid = Grid::new(8, 8, 4, 0.001, 0.001, 0.001).unwrap();
    let map = OpticalPropertyMap::homogeneous(
        &OpticalPropertyData::soft_tissue(),
        GridDimensions::from_grid(&grid),
    );
    let sensor = [Length::from_base(0.001); 3];
    for invalid in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let err = PhotoacousticScenario::new_typed(
            grid.clone(),
            Length::from_base(invalid),
            map.clone(),
            config(),
            vec![sensor],
        )
        .unwrap_err();
        assert!(matches!(
            err,
            KwaversError::Validation(ValidationError::InvalidValue { parameter, .. })
                if parameter == "wavelength"
        ));
    }

    let mismatched = OpticalPropertyMap::homogeneous(
        &OpticalPropertyData::soft_tissue(),
        GridDimensions::new(8, 8, 4, 0.002, 0.001, 0.001),
    );
    let err = PhotoacousticScenario::new_typed(
        grid,
        Length::from_unit::<Nanometer>(750.0),
        mismatched,
        config(),
        vec![sensor],
    )
    .unwrap_err();
    assert!(matches!(
        err,
        KwaversError::InvalidInput(message) if message.contains("optical map geometry")
    ));
}

#[test]
fn legacy_initial_pressure_exposes_zero_copy_quantities() {
    let result = InitialPressure {
        pressure: Array3::from_elem([2, 2, 2], 15_000.0),
        max_pressure: 15_000.0,
        fluence: Array3::from_elem([2, 2, 2], 1000.0),
    };
    assert!(std::ptr::eq(
        result.pressure_quantity().into_base(),
        std::ptr::from_ref(&result.pressure)
    ));
    assert!(std::ptr::eq(
        result.fluence_quantity().into_base(),
        std::ptr::from_ref(&result.fluence)
    ));
    assert_eq!(result.max_pressure_quantity().into_base(), 15_000.0);
}
