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

#[derive(Debug)]
struct ExplicitTransmitChannel {
    cells: Vec<[usize; 3]>,
    delay: f64,
    scale: f64,
    signal: SineWave,
}

impl Source for ExplicitTransmitChannel {
    fn create_mask(&self, grid: &Grid) -> leto::Array3<f64> {
        let mut mask = grid.array_zeros();
        for &cell in &self.cells {
            mask[cell] = 1.0;
        }
        mask
    }

    fn amplitude(&self, time: f64) -> f64 {
        self.scale * (std::f64::consts::TAU * 1e6 * (time - self.delay)).sin()
    }

    fn positions(&self) -> Vec<(f64, f64, f64)> {
        Vec::new()
    }

    fn signal(&self) -> &dyn Signal {
        &self.signal
    }
}

fn transmit_field(solver_type: SolverType, sources: Vec<Arc<dyn Source>>, d: f64) -> Vec<f64> {
    let grid = Grid::new(16, 16, 16, d, d, d).unwrap();
    let medium = HomogeneousMedium::new(1000.0, 1500.0, 0.0, 0.0, &grid);
    let mut builder = SimulationBuilder::new()
        .with_grid(grid)
        .with_medium(&medium);
    for source in sources {
        builder = builder.with_source(source);
    }
    let mut simulation = builder.build().unwrap();
    simulation.set_solver_config(SolverConfiguration {
        solver_type,
        max_steps: 10,
        ..Default::default()
    });
    simulation.run(6, 1e-7).unwrap();
    simulation
        .solver()
        .unwrap()
        .pressure_field()
        .iter()
        .copied()
        .collect()
}

#[test]
fn delayed_array_matches_explicit_rectangular_channels_in_public_cpu_solvers() {
    use aequitas::systems::si::{
        quantities::{Frequency, Length, Velocity},
        units::{Hertz, Meter, MeterPerSecond},
    };
    use kwavers_transducer::array_2d::{
        ArrayCurvature, TransducerArray2D, TransducerArray2DConfig,
    };

    let d = 2.0_f64.powi(-10);
    let m = Length::from_unit::<Meter>;
    let grid = Grid::new(16, 16, 16, d, d, d).unwrap();
    let mut array = TransducerArray2D::new(
        TransducerArray2DConfig {
            number_elements: 3,
            element_width: m(2.0 * d),
            element_length: m(2.0 * d),
            element_spacing: m(2.0 * d),
            curvature: ArrayCurvature::Flat,
            center_position: [m(7.0 * d), m(8.0 * d), m(8.0 * d)],
        },
        Velocity::from_unit::<MeterPerSecond>(1500.0),
        Frequency::from_unit::<Hertz>(1e6),
    )
    .unwrap();
    array.set_signal(Arc::new(SineWave::new(1e6, 1.0, 0.0)));
    let old_mask = array.create_mask(&grid);
    assert_eq!(old_mask.iter().filter(|&&x| x != 0.0).count(), 21);
    let simultaneous = array.clone();
    array.set_focus_distance(m(10.0 * d)).unwrap();
    assert_eq!(old_mask, array.create_mask(&grid));
    let paths = [
        (2.0 * d).hypot(10.0 * d),
        10.0 * d,
        (2.0 * d).hypot(10.0 * d),
    ];
    let delays = paths.map(|path| (paths[0] - path) / 1500.0);

    for solver_type in [SolverType::FDTD, SolverType::PSTD] {
        // Each channel occupies nine cells. PSTD independently normalizes each
        // channel by nine; compensate to preserve the logical union of twenty-one.
        let scale = if solver_type == SolverType::PSTD {
            9.0 / 21.0
        } else {
            1.0
        };
        let explicit: Vec<Arc<dyn Source>> = (0..3)
            .map(|e| {
                let cells = (4 + 2 * e..=6 + 2 * e)
                    .flat_map(|x| (7..=9).map(move |z| [x, 8, z]))
                    .collect();
                Arc::new(ExplicitTransmitChannel {
                    cells,
                    delay: delays[e],
                    scale,
                    signal: SineWave::new(1e6, 1.0, 0.0),
                }) as Arc<dyn Source>
            })
            .collect();
        let delayed = transmit_field(solver_type, vec![Arc::new(array.clone())], d);
        let expected = transmit_field(solver_type, explicit, d);
        let old = transmit_field(solver_type, vec![Arc::new(simultaneous.clone())], d);
        let legacy = transmit_field(
            solver_type,
            vec![Arc::new(LegacyScalarArray(simultaneous.clone()))],
            d,
        );
        assert!(old
            .iter()
            .zip(&legacy)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
        let norm = expected.iter().map(|x| x * x).sum::<f64>().sqrt();
        let error = delayed
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            .sqrt();
        let changed = delayed
            .iter()
            .zip(&old)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            .sqrt();
        assert!(norm > 0.0);
        assert!(
            error / norm < 1e-12,
            "{solver_type:?}: relative error {}",
            error / norm
        );
        assert!(
            changed / norm > 1e-6,
            "{solver_type:?}: delay did not alter field"
        );
    }
}

// Independently bypass the temporal trait, preserving the exact pre-fix scalar mask.
#[derive(Debug)]
struct LegacyScalarArray(kwavers_transducer::array_2d::TransducerArray2D);

impl Source for LegacyScalarArray {
    fn create_mask(&self, grid: &Grid) -> leto::Array3<f64> {
        self.0.create_mask(grid)
    }
    fn amplitude(&self, time: f64) -> f64 {
        self.0.amplitude(time)
    }
    fn positions(&self) -> Vec<(f64, f64, f64)> {
        self.0.positions()
    }
    fn signal(&self) -> &dyn Signal {
        self.0.signal()
    }
}
