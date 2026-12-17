use super::*;
use kwavers_core::constants::fundamental::{DENSITY_WATER_NOMINAL, SOUND_SPEED_WATER_SIM};
use kwavers_core::constants::numerical::MHZ_TO_HZ;
use kwavers_core::error::KwaversError;
use kwavers_grid::Grid;
use kwavers_medium::HomogeneousMedium;
use kwavers_receiver::{GridPoint, GridSensorSet};
use kwavers_signal::{Signal, SineWave};
use kwavers_solver::config::{SolverConfiguration, SolverType};
use kwavers_solver::feature::SolverFeature;
use kwavers_source::{PointSource, Source};
use std::sync::Arc;

/// Constant unit-amplitude signal: deterministic drive for source
/// forwarding tests (a sinusoid could cross zero at the sampled step).
#[derive(Debug, Clone)]
struct ConstantSignal;

impl Signal for ConstantSignal {
    fn amplitude(&self, _t: f64) -> f64 {
        1.0
    }

    fn frequency(&self, _t: f64) -> f64 {
        0.0
    }

    fn phase(&self, _t: f64) -> f64 {
        0.0
    }

    fn clone_box(&self) -> Box<dyn Signal> {
        Box::new(self.clone())
    }
}

#[test]
fn test_simulation_creation() {
    let grid = Grid::new(64, 64, 64, 1e-3, 1e-3, 1e-3).unwrap();
    let medium = HomogeneousMedium::new(
        DENSITY_WATER_NOMINAL,
        SOUND_SPEED_WATER_SIM,
        0.5,
        1.0,
        &grid,
    );

    let signal = Arc::new(SineWave::new(MHZ_TO_HZ, 1.0, 0.0));
    let source = PointSource::new((0.032, 0.032, 0.032), signal);
    let sources: Vec<Arc<dyn Source>> = vec![Arc::new(source)];

    let simulation = CoreSimulation::new(
        grid,
        &medium,
        sources,
        vec![],
        Box::new(kwavers_solver::interface::ConsoleProgressReporter::default()),
    )
    .unwrap();

    assert_eq!(simulation.statistics().num_sources, 1);
    assert_eq!(simulation.statistics().num_sensors, 0);
}

#[test]
fn test_feature_management() {
    let grid = Grid::new(32, 32, 32, 1e-3, 1e-3, 1e-3).unwrap();
    let medium = HomogeneousMedium::new(
        DENSITY_WATER_NOMINAL,
        SOUND_SPEED_WATER_SIM,
        0.5,
        1.0,
        &grid,
    );

    let mut simulation = CoreSimulation::new(
        grid,
        &medium,
        vec![],
        vec![],
        Box::new(kwavers_solver::interface::ConsoleProgressReporter::default()),
    )
    .unwrap();

    // Test enabling features
    assert!(simulation
        .enable_feature(SolverFeature::Reconstruction)
        .is_ok());
    assert!(simulation.is_feature_enabled(SolverFeature::Reconstruction));

    assert!(simulation
        .enable_feature(SolverFeature::GpuAcceleration)
        .is_ok());
    assert!(simulation.is_feature_enabled(SolverFeature::GpuAcceleration));
}

#[test]
fn test_simulation_builder() {
    let grid = Grid::new(32, 32, 32, 1e-3, 1e-3, 1e-3).unwrap();
    let medium = HomogeneousMedium::new(
        DENSITY_WATER_NOMINAL,
        SOUND_SPEED_WATER_SIM,
        0.5,
        1.0,
        &grid,
    );

    let signal = Arc::new(SineWave::new(MHZ_TO_HZ, 1.0, 0.0));
    let source = PointSource::new((0.016, 0.016, 0.016), signal);
    let source: Arc<dyn Source> = Arc::new(source);

    let simulation = SimulationBuilder::new()
        .with_grid(grid)
        .with_medium(&medium)
        .with_source(source)
        .with_feature(SolverFeature::Reconstruction)
        .build();

    let simulation = simulation.unwrap();
    assert!(simulation.is_feature_enabled(SolverFeature::Reconstruction));
}

#[test]
fn test_run_forwards_configured_source_to_solver() {
    let grid = Grid::new(16, 16, 16, 1e-3, 1e-3, 1e-3).unwrap();
    let medium = HomogeneousMedium::new(
        DENSITY_WATER_NOMINAL,
        SOUND_SPEED_WATER_SIM,
        0.5,
        1.0,
        &grid,
    );

    // Point source at the grid centre, driven at constant unit amplitude.
    let signal = Arc::new(ConstantSignal);
    let source: Arc<dyn Source> = Arc::new(PointSource::new((0.008, 0.008, 0.008), signal));
    // Sensors at the source point and three cells away.
    let sensor =
        GridSensorSet::from_points(vec![GridPoint::new(8, 8, 8), GridPoint::new(11, 8, 8)]);

    let mut simulation = SimulationBuilder::new()
        .with_grid(grid)
        .with_medium(&medium)
        .with_source(source)
        .with_sensor(sensor.clone())
        .build()
        .unwrap();

    let result = simulation.run(10, 1e-7).unwrap();
    assert!(result.success);
    assert_eq!(result.total_time, 10.0 * 1e-7);

    // The factory builds the solver with an empty GridSource; before the
    // fix the configured source never reached the solver, so the field —
    // and therefore every sensor sample — was identically zero.
    let solver = simulation.solver().expect("run must initialize the solver");
    let recorded = solver
        .recorded_sensor_pressure()
        .expect("registered sensors");
    // The public trait exposes recorded samples, not the reserved IVP slot.
    assert_eq!(recorded.shape(), [2, 10]);
    assert_eq!(recorded[[0, 9]], solver.pressure_field()[[8, 8, 8]]);
    assert_eq!(recorded[[1, 9]], solver.pressure_field()[[11, 8, 8]]);
    assert!(recorded.iter().any(|value| value.abs() > 0.0));
    let samples = sensor.sample_pressure(solver.pressure_field());
    assert!(
        samples
            .iter()
            .any(|sample| matches!(sample, Some(value) if value.abs() > 0.0)),
        "sensor recorded only zeros after 10 steps with a driven source: {samples:?}"
    );
}

#[test]
fn test_run_rejects_dt_that_differs_from_initialized_step() {
    let grid = Grid::new(16, 16, 16, 1e-3, 1e-3, 1e-3).unwrap();
    let medium = HomogeneousMedium::new(
        DENSITY_WATER_NOMINAL,
        SOUND_SPEED_WATER_SIM,
        0.5,
        1.0,
        &grid,
    );

    let mut simulation = CoreSimulation::new(
        grid,
        &medium,
        vec![],
        vec![],
        Box::new(kwavers_solver::interface::ConsoleProgressReporter::default()),
    )
    .unwrap();

    // The default solver configuration initializes the solver at dt = 1e-7.
    simulation.initialize().unwrap();

    // Before the fix this reported total_time = 100 × 2e-7 = 2 µs for a run
    // that actually advanced 100 × 1e-7 = 1 µs. It must now fail loudly.
    let before = simulation.solver().unwrap().statistics().current_step;
    let error = simulation.run(100, 2e-7).unwrap_err();
    assert!(matches!(error, KwaversError::InvalidInput(ref message)
            if message.contains("does not match the initialized solver time step")));
    assert_eq!(
        simulation.solver().unwrap().statistics().current_step,
        before
    );

    // A matching dt reports exactly the simulated time.
    let result = simulation.run(100, 1e-7).unwrap();
    assert!(result.success);
    assert_eq!(result.total_time, 100.0 * 1e-7);
}

#[test]
fn cpu_backends_register_ordered_sensors_before_first_step_or_reject_late_registration() {
    // Second-order k-space refuses the time-varying point source this
    // registration uses. First-order spectral propagation is `PSTD`.
    for solver_type in [SolverType::FDTD, SolverType::PSTD] {
        let grid = Grid::new(16, 16, 16, 1e-3, 1e-3, 1e-3).unwrap();
        let medium = HomogeneousMedium::new(
            DENSITY_WATER_NOMINAL,
            SOUND_SPEED_WATER_SIM,
            0.0,
            0.0,
            &grid,
        );
        let mut simulation = SimulationBuilder::new()
            .with_grid(grid)
            .with_medium(&medium)
            .with_sensor(GridSensorSet::from_points(vec![GridPoint::new(8, 8, 8)]))
            .build()
            .unwrap();
        simulation.set_solver_config(SolverConfiguration {
            solver_type,
            max_steps: 10,
            ..Default::default()
        });
        simulation.initialize().unwrap();
        assert!(simulation
            .solver()
            .unwrap()
            .recorded_sensor_pressure()
            .is_none());
        simulation
            .add_source(Arc::new(PointSource::new(
                (0.008, 0.008, 0.008),
                Arc::new(ConstantSignal),
            )))
            .unwrap();
        simulation
            .add_sensor(GridSensorSet::from_points(vec![GridPoint::new(10, 8, 8)]))
            .unwrap();
        let invalid = simulation.add_sensor(GridSensorSet::from_points(vec![
            GridPoint::new(1, 1, 1),
            GridPoint::new(16, 1, 1),
        ]));
        assert!(matches!(invalid, Err(KwaversError::Validation(_))));
        assert_eq!(simulation.statistics().num_sensors, 2);
        simulation.run(4, 1e-7).unwrap();
        let prefix = simulation
            .solver()
            .unwrap()
            .recorded_sensor_pressure()
            .expect("four advanced samples");
        assert_eq!(prefix.shape(), [2, 4]);
        simulation.run(6, 1e-7).unwrap();
        let solver = simulation.solver().unwrap();
        let samples = solver
            .recorded_sensor_pressure()
            .expect("registered sensors");
        assert_eq!(samples.shape(), [2, 10]);
        for row in 0..2 {
            for step in 0..4 {
                assert_eq!(samples[[row, step]], prefix[[row, step]]);
            }
        }
        assert_eq!(samples[[0, 9]], solver.pressure_field()[[8, 8, 8]]);
        assert_eq!(samples[[1, 9]], solver.pressure_field()[[10, 8, 8]]);
        assert!(samples.iter().any(|value| value.abs() > 0.0));
        let error = simulation
            .add_sensor(GridSensorSet::from_points(vec![GridPoint::new(3, 3, 3)]))
            .unwrap_err();
        assert!(matches!(error, KwaversError::InvalidInput(ref message)
                if message == "Cannot add pressure sensors after recording starts"));
        assert_eq!(simulation.statistics().num_sensors, 2);
    }
}

#[test]
fn second_order_refuses_the_time_varying_source_before_any_sample_is_recorded() {
    let grid = Grid::new(16, 16, 16, 1e-3, 1e-3, 1e-3).unwrap();
    let medium = HomogeneousMedium::new(
        DENSITY_WATER_NOMINAL,
        SOUND_SPEED_WATER_SIM,
        0.0,
        0.0,
        &grid,
    );
    let mut simulation = SimulationBuilder::new()
        .with_grid(grid)
        .with_medium(&medium)
        .with_sensor(GridSensorSet::from_points(vec![GridPoint::new(8, 8, 8)]))
        .build()
        .unwrap();
    simulation.set_solver_config(SolverConfiguration {
        solver_type: SolverType::KSpaceSecondOrder,
        max_steps: 10,
        ..Default::default()
    });
    simulation.initialize().unwrap();
    let error = simulation
        .add_source(Arc::new(PointSource::new(
            (0.008, 0.008, 0.008),
            Arc::new(ConstantSignal),
        )))
        .unwrap_err();
    assert!(
        matches!(error, KwaversError::FeatureNotAvailable(ref message)
            if message.contains("does not support time-varying sources"))
    );
    assert!(simulation
        .solver()
        .unwrap()
        .recorded_sensor_pressure()
        .is_none());
}
