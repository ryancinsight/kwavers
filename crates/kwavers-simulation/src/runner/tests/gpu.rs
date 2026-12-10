use super::*;

#[cfg(feature = "gpu")]
#[test]
fn gpu_selection_rejects_unsupported_thermal_coupling_before_device_acquisition() {
    use crate::configs::ThermalConfig;

    let grid = Grid::new(8, 8, 8, 1.0e-3, 1.0e-3, 1.0e-3).expect("valid test grid");
    let medium = HomogeneousMedium::from_minimal(1000.0, 1500.0, &grid);
    let thermal = ThermalConfig::default();
    let mut request = gpu_request(&grid, &medium);
    request.thermal = Some(&thermal);

    let error = SimulationRunner::run(&request, Vec::new())
        .expect_err("Hephaestus PSTD does not yet implement thermal coupling");

    assert_eq!(
        error.to_string(),
        "Feature not available: Hephaestus PSTD does not support coupled thermal propagation"
    );
}

#[cfg(feature = "gpu")]
#[test]
fn hephaestus_pstd_rejects_ordered_sensor_indices_before_device_acquisition() {
    use kwavers_core::error::KwaversError;

    let grid = Grid::new(8, 8, 8, 1.0e-3, 1.0e-3, 1.0e-3).expect("valid test grid");
    let medium = HomogeneousMedium::from_minimal(1000.0, 1500.0, &grid);

    for indices in [vec![(4, 4, 4)], Vec::new()] {
        let request = SimulationRunRequest {
            transducer_ordered_indices: Some(indices),
            ..gpu_request(&grid, &medium)
        };

        let error = SimulationRunner::run(&request, Vec::new())
            .expect_err("Hephaestus PSTD rejects explicit sensor ordering");

        let KwaversError::FeatureNotAvailable(message) = error else {
            panic!("expected FeatureNotAvailable for explicit sensor ordering, got {error:?}");
        };
        assert!(message.contains("explicit transducer sensor ordering"));
    }
}

#[cfg(feature = "gpu")]
#[test]
fn gpu_selection_rejects_sensor_shape_before_device_acquisition() {
    use leto::Array3;

    let grid = Grid::new(8, 8, 8, 1.0e-3, 1.0e-3, 1.0e-3).expect("valid test grid");
    let medium = HomogeneousMedium::from_minimal(1000.0, 1500.0, &grid);
    let mut request = gpu_request(&grid, &medium);
    request.sensor_mask = Some(Array3::from_elem([8, 7, 8], false));

    let error = SimulationRunner::run(&request, Vec::new())
        .expect_err("sensor geometry must fail before device acquisition");

    assert_eq!(
        error.to_string(),
        "Dimension mismatch: sensor_mask shape [8, 7, 8]; expected [8, 8, 8]"
    );
}

/// The provider refuses zero steps before it acquires a device. The
/// Leto dispatch refuses them with another message, so handing back its
/// outcome in place of the refusal fails this test.
#[cfg(feature = "gpu")]
#[test]
fn gpu_selection_reports_the_provider_rejection() {
    let grid = Grid::new(8, 8, 8, 1.0e-3, 1.0e-3, 1.0e-3).expect("valid test grid");
    let medium = HomogeneousMedium::from_minimal(1000.0, 1500.0, &grid);
    let mut request = gpu_request(&grid, &medium);
    request.time_steps = 0;
    request.sensor_mask = Some(leto::Array3::from_elem([8, 8, 8], true));

    let error = SimulationRunner::run(&request, Vec::new())
        .expect_err("zero time steps violate the GPU PSTD batch contract");

    assert_eq!(
        error.to_string(),
        "Invalid input: GPU PSTD requires time_steps > 0 and finite positive dt; got steps=0 dt=0.0000001"
    );
}

/// The provider refuses two absorption exponents while it prepares the
/// medium snapshot; the Leto dispatch returns `Ok` for this request.
#[cfg(feature = "gpu")]
#[test]
fn gpu_selection_reports_the_provider_medium_rejection() {
    use kwavers_medium::heterogeneous::HeterogeneousMedium;

    let grid = Grid::new(8, 8, 8, 1.0e-3, 1.0e-3, 1.0e-3).expect("valid test grid");
    let uniform = HomogeneousMedium::from_minimal(1000.0, 1500.0, &grid);
    let mut medium = HeterogeneousMedium::new(8, 8, 8, false);
    medium
        .sound_speed
        .iter_mut()
        .for_each(|value| *value = 1_500.0);
    medium.density.iter_mut().for_each(|value| *value = 1_000.0);
    medium
        .absorption
        .fill(aequitas::systems::si::quantities::ReciprocalLength::from_base(0.2));
    medium
        .alpha_power
        .fill(aequitas::systems::si::quantities::Dimensionless::from_base(
            1.3,
        ));
    medium.alpha_power.set(
        [0, 0, 1],
        aequitas::systems::si::quantities::Dimensionless::from_base(1.7),
    );
    let request = SimulationRunRequest {
        medium: &medium,
        sensor_mask: Some(leto::Array3::from_elem([8, 8, 8], true)),
        ..gpu_request(&grid, &uniform)
    };

    let error = SimulationRunner::run(&request, Vec::new())
        .expect_err("two absorption exponents violate the GPU PSTD medium contract");

    assert_eq!(
        error.to_string(),
        "Feature not available: Hephaestus PSTD requires one active absorption exponent; medium flat index 1 uses 1.7"
    );
}

/// The provider has no Dirichlet pressure source and refuses one while it
/// assembles the source schedule, before it acquires a device. The Leto
/// dispatch runs this request (`leto_selection_runs_a_dirichlet_pressure_source`),
/// so a fall-back to it on this refusal returns a record.
#[cfg(feature = "gpu")]
#[test]
fn gpu_selection_reports_the_provider_source_rejection() {
    let grid = Grid::new(8, 8, 8, 1.0e-3, 1.0e-3, 1.0e-3).expect("valid test grid");
    let medium = HomogeneousMedium::from_minimal(1000.0, 1500.0, &grid);
    let request = dirichlet_source_request(&grid, &medium, FftBackend::Hephaestus);

    let error = SimulationRunner::run(&request, Vec::new())
        .expect_err("the GPU PSTD provider has no Dirichlet pressure source");

    assert_eq!(
        error.to_string(),
        "Invalid input: GPU PSTD does not support Dirichlet pressure sources"
    );
}

/// The provider requests a `max_buffer_size` of 128 MiB (134217728
/// bytes). The packed PML buffer of a 256x256x256 grid holds three `f32`
/// values for each of 16777216 points: 201326592 bytes. With the sensor
/// the Leto dispatch returns `Ok` for this request, so handing back its
/// outcome in place of the refusal fails this test.
#[cfg(feature = "gpu")]
#[test]
#[ignore = "requires a GPU device"]
fn gpu_selection_reports_a_plan_beyond_device_capacity() {
    use kwavers_core::error::KwaversError;

    let grid = Grid::new(256, 256, 256, 1.0e-3, 1.0e-3, 1.0e-3).expect("valid test grid");
    let medium = HomogeneousMedium::from_minimal(1000.0, 1500.0, &grid);
    let mut request = gpu_request(&grid, &medium);
    request.time_steps = 1;
    let mut sensor_mask = leto::Array3::from_elem([256, 256, 256], false);
    sensor_mask[[128, 128, 128]] = true;
    request.sensor_mask = Some(sensor_mask);

    let error = SimulationRunner::run(&request, Vec::new())
        .expect_err("the packed PML buffer exceeds the buffer size the provider requests");

    assert!(
        matches!(error, KwaversError::ResourceLimitExceeded { .. }),
        "{error:?}"
    );
    assert_eq!(
        error.to_string(),
        "Resource limit exceeded: GPU PSTD buffer `pml_xyz` needs 201326592 bytes; the device enables max_buffer_size = 134217728 bytes"
    );
}

/// The provider requests a `max_buffer_size` of 128 MiB (134217728
/// bytes). A full sensor mask on a 16x16x16 grid records 4096 traces;
/// 8193 steps hold 134234112 bytes in `sensor_data`. With the sensors
/// the Leto dispatch returns `Ok` for this request, so handing back its
/// outcome in place of the refusal fails this test. A check moved
/// after the first run buffer panics in the uncaptured-error handler
/// instead of returning here, so this test also pins the check order.
#[cfg(feature = "gpu")]
#[test]
#[ignore = "requires a GPU device"]
fn gpu_selection_reports_a_run_beyond_device_capacity() {
    use kwavers_core::error::KwaversError;

    let grid = Grid::new(16, 16, 16, 1.0e-3, 1.0e-3, 1.0e-3).expect("valid test grid");
    let medium = HomogeneousMedium::from_minimal(1000.0, 1500.0, &grid);
    let mut request = gpu_request(&grid, &medium);
    request.time_steps = 8193;
    request.sensor_mask = Some(leto::Array3::from_elem([16, 16, 16], true));

    let error = SimulationRunner::run(&request, Vec::new())
        .expect_err("the record buffer exceeds the buffer size the provider requests");

    assert!(
        matches!(error, KwaversError::ResourceLimitExceeded { .. }),
        "{error:?}"
    );
    assert_eq!(
        error.to_string(),
        "Resource limit exceeded: GPU PSTD buffer `sensor_data` needs 134234112 bytes; the device enables max_buffer_size = 134217728 bytes"
    );
}

/// The same grid with 8192 steps records exactly 134217728 bytes, the
/// limit the provider requests, and runs.
#[cfg(feature = "gpu")]
#[test]
#[ignore = "requires a GPU device"]
fn gpu_selection_runs_a_run_within_device_capacity() {
    let grid = Grid::new(16, 16, 16, 1.0e-3, 1.0e-3, 1.0e-3).expect("valid test grid");
    let medium = HomogeneousMedium::from_minimal(1000.0, 1500.0, &grid);
    let mut request = gpu_request(&grid, &medium);
    request.time_steps = 8192;
    request.sensor_mask = Some(leto::Array3::from_elem([16, 16, 16], true));

    let result = SimulationRunner::run(&request, Vec::new())
        .expect("a record at exactly the device buffer limit runs");

    assert_eq!(result.sensor_data.shape(), [4096, 8192]);
}

#[cfg(feature = "gpu")]
#[test]
#[ignore = "requires a GPU device"]
fn gpu_selection_executes_a_hephaestus_request_on_a_device() {
    use leto::{Array2, Array3};

    let grid = Grid::new(7, 4, 3, 1.0e-3, 1.0e-3, 1.0e-3).expect("valid test grid");
    let medium = HomogeneousMedium::from_minimal(1000.0, 1500.0, &grid);
    let mut request = gpu_request(&grid, &medium);
    request.time_steps = 3;
    let mut source_mask = Array3::zeros([7, 4, 3]);
    source_mask[[3, 2, 1]] = 1.0;
    request.grid_source = GridSource {
        p_mask: Some(source_mask),
        p_signal: Some(
            Array2::from_shape_vec([1, 3], vec![0.0, 1.0, 0.0])
                .expect("source signal matches the requested steps"),
        ),
        ..GridSource::new_empty()
    };
    let mut sensor_mask = Array3::from_elem([7, 4, 3], false);
    sensor_mask[[3, 2, 1]] = true;
    request.sensor_mask = Some(sensor_mask);

    let result = SimulationRunner::run(&request, Vec::new())
        .expect("Hephaestus executes the selected PSTD request");

    assert_eq!(result.sensor_data.shape(), [1, 3]);
    assert!(result.sensor_data.iter().all(|value| value.is_finite()));
    assert!(result.sensor_data.iter().any(|&value| value != 0.0));
}

#[cfg(feature = "gpu")]
#[test]
#[ignore = "requires a GPU device"]
fn gpu_runner_records_a_gated_grid_velocity_tone() {
    use aequitas::systems::si::quantities::{Angle, Dimensionless, Frequency, Velocity};
    use kwavers_source::{GridVelocityTone, SourceMode, VelocityTonePoint};

    let grid = Grid::new(8, 8, 8, 1e-3, 1e-3, 1e-3).unwrap();
    let medium = HomogeneousMedium::from_minimal(1000.0, 1500.0, &grid);
    let mut request = gpu_request(&grid, &medium);
    request.time_steps = 35;
    let point = [4, 4, 4];
    let mut sensors = leto::Array3::from_elem([8, 8, 8], false);
    sensors[point] = true;
    request.sensor_mask = Some(sensors);
    request.grid_source.u_mode = SourceMode::AdditiveNoCorrection;
    request.grid_source.u_tone = Some(
        GridVelocityTone::new(
            &grid,
            Frequency::from_base(100_000.0),
            31..34,
            [VelocityTonePoint {
                position: point,
                weight: Dimensionless::from_base(1.0),
                amplitude: [0.001, 0.0, 0.0].map(Velocity::from_base),
                phase: [Angle::from_base(0.0); 3],
            }],
        )
        .unwrap(),
    );
    let trace = SimulationRunner::run(&request, Vec::new())
        .unwrap()
        .sensor_data;
    assert_eq!(trace.shape(), [1, 35]);
    assert!(trace.iter().take(31).all(|&p| p == 0.0));
    assert!(trace.iter().all(|p| p.is_finite()));
    assert!(trace.iter().skip(31).any(|p| p.abs() > 0.01));
}
