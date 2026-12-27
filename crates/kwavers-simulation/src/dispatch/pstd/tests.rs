use super::{power_law_absorption_mode, prepare_solver, run};
use crate::configs::NonlinearConfig;
use crate::dispatch::test_support::{centre_source, request};
use crate::types::SimulationRunRequest;
use kwavers_core::error::{KwaversError, ValidationError};
use kwavers_grid::Grid;
use kwavers_medium::heterogeneous::HeterogeneousMedium;
use kwavers_medium::homogeneous::HomogeneousMedium;
use kwavers_physics::acoustics::mechanics::absorption::AbsorptionMode;
use kwavers_solver::forward::pstd::config::PowerLawDispersion;

/// The requested dispersion reaches the PSTD solver: at `y = 1` the causal
/// form is rejected with its alternative named, and absorption without
/// dispersion builds.
#[test]
fn power_law_dispersion_reaches_the_pstd_solver() {
    let grid = Grid::uniform(16, 1e-3).expect("valid uniform grid");
    let medium = HomogeneousMedium::new(1000.0, 1500.0, 0.0, 0.0, &grid);
    let unit_exponent = NonlinearConfig::default()
        .with_alpha_coeff(0.5)
        .with_alpha_power(1.0);

    let causal = request(&grid, &medium, &unit_exponent);
    let Err(KwaversError::Validation(ValidationError::ConstraintViolation { message })) =
        prepare_solver(&causal, Vec::new())
    else {
        panic!("the causal form must reject y = 1");
    };
    assert!(
        message.contains("PowerLawDispersion::Omitted"),
        "the rejection names its alternative: {message}"
    );

    let omitted_config = unit_exponent.with_power_law_dispersion(PowerLawDispersion::Omitted);
    let omitted = request(&grid, &medium, &omitted_config);
    let (_, solver_grid) =
        prepare_solver(&omitted, Vec::new()).expect("absorption without dispersion admits y = 1");
    assert_eq!(
        (solver_grid.nx, solver_grid.ny, solver_grid.nz),
        (16, 16, 16)
    );
}

fn heterogeneous_medium(absorbing_voxel: Option<[usize; 3]>) -> HeterogeneousMedium {
    const N: usize = 4;
    let mut medium = HeterogeneousMedium::new_acoustic_only(N, N, N, true);
    medium.sound_speed = leto::Array3::from_elem((N, N, N), 1500.0);
    medium.density = leto::Array3::from_elem((N, N, N), 1000.0);
    if let Some(index) = absorbing_voxel {
        medium.absorption.set(
            index,
            aequitas::systems::si::quantities::ReciprocalLength::from_base(0.5),
        );
    }
    medium
}

/// Absorption that is zero at the origin and positive elsewhere is
/// absorption: the solver is told to read the medium per voxel.
#[test]
fn a_medium_absorbing_away_from_the_origin_is_not_lossless() {
    let grid = Grid::new(4, 4, 4, 1.0e-3, 1.0e-3, 1.0e-3).expect("grid");
    let medium = heterogeneous_medium(Some([2, 1, 3]));
    assert_eq!(medium.absorption.get([0, 0, 0]).into_base(), 0.0);
    assert_eq!(
        power_law_absorption_mode(&medium, &grid, 0.0, 1.5),
        AbsorptionMode::PowerLaw {
            alpha_coeff: None,
            alpha_power: 1.5
        }
    );
}

#[test]
fn a_medium_without_absorption_is_lossless() {
    let grid = Grid::new(4, 4, 4, 1.0e-3, 1.0e-3, 1.0e-3).expect("grid");
    let medium = heterogeneous_medium(None);
    assert_eq!(
        power_law_absorption_mode(&medium, &grid, 0.0, 1.5),
        AbsorptionMode::Lossless
    );
}

#[test]
fn an_explicit_coefficient_outranks_the_medium() {
    let grid = Grid::new(4, 4, 4, 1.0e-3, 1.0e-3, 1.0e-3).expect("grid");
    let medium = heterogeneous_medium(None);
    assert_eq!(
        power_law_absorption_mode(&medium, &grid, 0.75, 1.1),
        AbsorptionMode::PowerLaw {
            alpha_coeff: Some(0.75),
            alpha_power: 1.1
        }
    );
}

#[test]
fn pstd_dispatch_rejects_invalid_reference_for_active_medium_loss() {
    use crate::runner::SimulationRunner;
    use aequitas::systems::si::quantities::Frequency;

    let grid = Grid::new(4, 4, 4, 1.0e-3, 1.0e-3, 1.0e-3).unwrap();
    let water = HomogeneousMedium::new(1000.0, 1500.0, 0.0, 0.0, &grid);
    let implicit = NonlinearConfig::default();
    let mut active = heterogeneous_medium(Some([2, 1, 3]));
    active.reference_frequency = Frequency::from_base(0.0);
    let req = SimulationRunRequest {
        medium: &active,
        ..request(&grid, &water, &implicit)
    };
    assert!(matches!(
        SimulationRunner::run(&req, Vec::new()),
        Err(KwaversError::Validation(ValidationError::ConstraintViolation { message }))
            if message.contains("medium alpha coefficient must be finite")
    ));

    let mut zero_loss = heterogeneous_medium(None);
    zero_loss.reference_frequency = active.reference_frequency;
    let zero = SimulationRunRequest {
        medium: &zero_loss,
        ..request(&grid, &water, &implicit)
    };
    assert!(SimulationRunner::run(&zero, Vec::new()).is_ok());

    let explicit = implicit.with_alpha_coeff(0.75).with_alpha_power(1.5);
    let overridden = SimulationRunRequest {
        medium: &active,
        ..request(&grid, &water, &explicit)
    };
    assert!(SimulationRunner::run(&overridden, Vec::new()).is_ok());
}

/// A request without a sensor mask, and one whose mask has no true element,
/// run and record nothing: `(0, time_steps)` for the three steps, and
/// `(0, 2)` when `record_start_index = 2` skips one sample, the columns
/// the same request with sensors would record. The result carries no other
/// record.
#[test]
fn a_request_without_sensors_returns_an_empty_record() {
    let grid = Grid::new(7, 4, 3, 1.0e-3, 1.0e-3, 1.0e-3).expect("valid grid");
    let medium = HomogeneousMedium::new(1000.0, 1500.0, 0.0, 0.0, &grid);
    let nonlinear = NonlinearConfig::default();
    let no_true_element = leto::Array3::from_elem([7, 4, 3], false);

    for (mask, record_start_index, columns) in [
        (None, 0, 3),
        (Some(no_true_element.clone()), 0, 3),
        (Some(no_true_element), 2, 2),
    ] {
        let request = SimulationRunRequest {
            time_steps: 3,
            dt: 1.0e-7,
            grid_source: centre_source(),
            sensor_mask: mask,
            record_start_index,
            ..request(&grid, &medium, &nonlinear)
        };

        let result = run(&request, Vec::new()).expect("a request without sensors runs");

        assert_eq!(result.sensor_data.shape(), [0, columns]);
        assert!(result.ux_data.is_none() && result.uy_data.is_none() && result.uz_data.is_none());
        assert!(result.ix_data.is_none() && result.iy_data.is_none() && result.iz_data.is_none());
        assert!(result.stats.is_none() && result.velocity_stats.is_none());
    }
}

/// One request without a sensor mask through both FFT backends: each returns
/// the record with no rows, and neither returns an error.
#[cfg(feature = "gpu")]
#[test]
#[ignore = "requires a GPU device"]
fn both_backends_return_an_empty_record_for_a_request_without_sensors() {
    use crate::runner::SimulationRunner;
    use kwavers_solver::config::FftBackend;

    let grid = Grid::new(7, 4, 3, 1.0e-3, 1.0e-3, 1.0e-3).expect("valid grid");
    let medium = HomogeneousMedium::new(1000.0, 1500.0, 0.0, 0.0, &grid);
    let nonlinear = NonlinearConfig::default();

    for fft_backend in [FftBackend::Leto, FftBackend::Hephaestus] {
        let request = SimulationRunRequest {
            fft_backend,
            time_steps: 3,
            dt: 1.0e-7,
            grid_source: centre_source(),
            ..request(&grid, &medium, &nonlinear)
        };

        let result =
            SimulationRunner::run(&request, Vec::new()).expect("a request without sensors runs");

        assert_eq!(result.sensor_data.shape(), [0, 3], "{fft_backend:?}");
    }
}

#[test]
fn leto_pstd_ordered_sensor_indices_override_the_mask() {
    use crate::runner::SimulationRunner;

    let grid = Grid::new(7, 4, 3, 1.0e-3, 1.0e-3, 1.0e-3).expect("valid grid");
    let medium = HomogeneousMedium::new(1000.0, 1500.0, 0.0, 0.0, &grid);
    let nonlinear = NonlinearConfig::default();
    let mut populated_mask = leto::Array3::from_elem([7, 4, 3], false);
    populated_mask[[0, 0, 0]] = true;
    populated_mask[[1, 0, 0]] = true;

    for (sensor_mask, indices, rows) in [
        (None, vec![(3, 2, 1)], 1),
        (
            Some(leto::Array3::from_elem([7, 4, 3], false)),
            vec![(3, 2, 1)],
            1,
        ),
        (Some(populated_mask.clone()), vec![(3, 2, 1)], 1),
        (Some(populated_mask), Vec::new(), 0),
    ] {
        let request = SimulationRunRequest {
            time_steps: 3,
            dt: 1.0e-7,
            grid_source: centre_source(),
            sensor_mask,
            transducer_ordered_indices: Some(indices),
            ..request(&grid, &medium, &nonlinear)
        };

        let result = SimulationRunner::run(&request, Vec::new())
            .expect("Leto PSTD accepts explicit sensor ordering");

        assert_eq!(result.sensor_data.shape(), [rows, 3]);
    }
}

#[test]
fn pstd_ivp_p_final_matches_last_recorded_sensor_sample() {
    use kwavers_source::GridSource;

    let grid = Grid::new(16, 16, 16, 1.0e-3, 1.0e-3, 1.0e-3).expect("valid grid");
    let medium = HomogeneousMedium::new(1000.0, 1500.0, 0.0, 0.0, &grid);
    let nonlinear = NonlinearConfig::default();

    let mut p0 = leto::Array3::zeros([16, 16, 16]);
    p0[[8, 8, 8]] = 10.0;
    let source = GridSource {
        p0: Some(p0),
        ..GridSource::new_empty()
    };
    let mut sensor_mask = leto::Array3::from_elem([16, 16, 16], false);
    sensor_mask[[8, 8, 8]] = true;
    sensor_mask[[9, 8, 8]] = true;

    let nt = 6;
    let req = SimulationRunRequest {
        time_steps: nt,
        dt: 2.0e-7,
        grid_source: source,
        sensor_mask: Some(sensor_mask),
        record_modes: vec!["p".to_owned(), "p_max".to_owned(), "p_final".to_owned()],
        record_start_index: 1,
        ..request(&grid, &medium, &nonlinear)
    };

    let result = run(&req, Vec::new()).expect("IVP PSTD run succeeds");
    assert_eq!(result.sensor_data.shape(), [2, nt]);

    let stats = result.stats.expect("sensor stats recorded");
    let p_final = stats.p_final;
    let (_, _, _, p_final_field) = result.full_grid_stats.expect("full grid stats recorded");

    for (row, idx) in [(0, [8, 8, 8]), (1, [9, 8, 8])] {
        let last_sample = result.sensor_data[[row, nt - 1]];
        assert_eq!(
            p_final[row],
            last_sample,
            "sensor p_final[{row}] must match sensor_data[{row}, {}]",
            nt - 1
        );
        assert_eq!(
            p_final_field[idx],
            last_sample,
            "full-grid p_final_field{idx:?} must match sensor_data[{row}, {}]",
            nt - 1
        );
    }
}
