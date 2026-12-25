//! `SimulationRunner` dispatch-selection tests.
//! Moved out of `runner.rs` so the dispatch module stays under the
//! 500-line file budget; no behavior change.

use super::SimulationRunner;
use crate::types::SimulationRunRequest;
use kwavers_grid::Grid;
use kwavers_medium::HomogeneousMedium;
use kwavers_solver::config::{FftBackend, SolverType};
use kwavers_solver::forward::fdtd::config::KSpaceCorrectionMode;
use kwavers_solver::forward::pstd::config::CompatibilityMode;
use kwavers_source::{GridSource, SourceMode};

mod ct_interface;
#[cfg(feature = "gpu")]
mod fft_capacity;
mod frequency_domain;

const HYBRID_REFUSAL: &str = "Feature not available: SolverType::Hybrid is not supported by \
     SimulationRunner: HybridSolver builds its inner solvers with an empty grid source and \
     keeps them private, so the request's grid source and sensor recording cannot reach \
     them; select SolverType::PSTD or SolverType::FDTD";

fn gpu_request<'a>(grid: &'a Grid, medium: &'a HomogeneousMedium) -> SimulationRunRequest<'a> {
    SimulationRunRequest {
        grid,
        medium,
        time_steps: 8,
        dt: 1.0e-7,
        solver_type: SolverType::PSTD,
        fft_backend: FftBackend::Hephaestus,
        pml: None,
        helmholtz: None,
        nonlinear: None,
        thermal: None,
        poroelastic: None,
        compatibility_mode: CompatibilityMode::Optimal,
        kspace_correction: KSpaceCorrectionMode::None,
        axisymmetric: false,
        grid_source: GridSource::default(),
        sensor_mask: None,
        transducer_ordered_indices: None,
        sensor_directivity: None,
        record_modes: Vec::new(),
        record_start_index: 0,
        transducers_for_rs: &[],
        elastic_velocity_source: None,
        elastic_ivp_axis: None,
    }
}

fn leto_request<'a>(grid: &'a Grid, medium: &'a HomogeneousMedium) -> SimulationRunRequest<'a> {
    SimulationRunRequest {
        fft_backend: FftBackend::Leto,
        sensor_mask: Some(leto::Array3::from_elem([8, 8, 8], true)),
        ..gpu_request(grid, medium)
    }
}

/// A pressure source of mode `Dirichlet` at the grid centre, for the
/// backend selected: the Leto solver runs it, and the Hephaestus
/// provider has no such source.
fn dirichlet_source_request<'a>(
    grid: &'a Grid,
    medium: &'a HomogeneousMedium,
    fft_backend: FftBackend,
) -> SimulationRunRequest<'a> {
    let mut mask = leto::Array3::zeros([8, 8, 8]);
    mask[[4, 4, 4]] = 1.0;
    SimulationRunRequest {
        fft_backend,
        sensor_mask: Some(leto::Array3::from_elem([8, 8, 8], true)),
        grid_source: GridSource {
            p_mask: Some(mask),
            p_signal: Some(
                leto::Array2::from_shape_vec([1, 8], vec![1.0; 8])
                    .expect("one signal row of eight steps"),
            ),
            p_mode: SourceMode::Dirichlet,
            ..GridSource::new_empty()
        },
        ..gpu_request(grid, medium)
    }
}

/// `f64` prints these values as `0`, `-0.0000001`, `NaN` and `inf`.
#[test]
fn leto_selection_refuses_a_time_step_that_is_not_finite_and_positive() {
    let grid = Grid::new(8, 8, 8, 1.0e-3, 1.0e-3, 1.0e-3).expect("valid test grid");
    let medium = HomogeneousMedium::from_minimal(1000.0, 1500.0, &grid);
    for (dt, printed) in [
        (0.0, "0"),
        (-1.0e-7, "-0.0000001"),
        (f64::NAN, "NaN"),
        (f64::INFINITY, "inf"),
    ] {
        let mut request = leto_request(&grid, &medium);
        request.dt = dt;

        let error = SimulationRunner::run(&request, Vec::new())
            .expect_err("the PSTD solver cannot advance by this time step");

        assert_eq!(
            error.to_string(),
            format!("Invalid input: PSTDConfig.dt must be finite and positive; got {printed}")
        );
    }
}

#[test]
fn leto_selection_refuses_zero_time_steps() {
    let grid = Grid::new(8, 8, 8, 1.0e-3, 1.0e-3, 1.0e-3).expect("valid test grid");
    let medium = HomogeneousMedium::from_minimal(1000.0, 1500.0, &grid);
    let mut request = leto_request(&grid, &medium);
    request.time_steps = 0;

    let error = SimulationRunner::run(&request, Vec::new())
        .expect_err("a PSTD run of zero steps records nothing");

    assert_eq!(
        error.to_string(),
        "Invalid input: PSTD requires time_steps > 0; got 0"
    );
}

/// The request the two refusal tests start from runs.
#[test]
fn leto_selection_runs_the_request_the_refusals_start_from() {
    let grid = Grid::new(8, 8, 8, 1.0e-3, 1.0e-3, 1.0e-3).expect("valid test grid");
    let medium = HomogeneousMedium::from_minimal(1000.0, 1500.0, &grid);
    let request = leto_request(&grid, &medium);

    let result = SimulationRunner::run(&request, Vec::new())
        .expect("eight steps at 100 ns on an 8x8x8 grid run");

    assert_eq!(result.sensor_data.shape(), [512, 8]);
}

/// The request of `gpu_selection_reports_the_provider_source_rejection`
/// runs on the Leto solver, so a fall-back to it would return a record.
#[test]
fn leto_selection_runs_a_dirichlet_pressure_source() {
    let grid = Grid::new(8, 8, 8, 1.0e-3, 1.0e-3, 1.0e-3).expect("valid test grid");
    let medium = HomogeneousMedium::from_minimal(1000.0, 1500.0, &grid);
    let request = dirichlet_source_request(&grid, &medium, FftBackend::Leto);

    let result = SimulationRunner::run(&request, Vec::new())
        .expect("the Leto solver runs a Dirichlet pressure source");

    assert_eq!(result.sensor_data.shape(), [512, 8]);
}

#[test]
fn fdtd_sample_dispatch_keeps_the_driven_steps_and_ivp_convention() {
    use leto::{Array2, Array3};

    let grid = Grid::new(8, 8, 8, 1e-3, 1e-3, 1e-3).unwrap();
    let medium = HomogeneousMedium::from_minimal(1000.0, 1500.0, &grid);
    let mut req = dirichlet_source_request(&grid, &medium, FftBackend::Leto);
    req.solver_type = SolverType::FDTD;
    req.time_steps = 4;
    let point = [4, 4, 4];
    let mut sensor_mask = Array3::from_elem([8, 8, 8], false);
    sensor_mask[point] = true;
    req.sensor_mask = Some(sensor_mask);
    req.grid_source.p_signal =
        Some(Array2::from_shape_vec([1, 4], vec![2.0, -3.0, 4.0, 7.0]).unwrap());

    let run = |request: &SimulationRunRequest<'_>| {
        SimulationRunner::run(request, Vec::new())
            .unwrap()
            .sensor_data
    };
    let driven = run(&req);
    assert_eq!(driven.shape(), [1, 4]);
    assert_eq!(driven.as_slice().unwrap(), &[2.0, -3.0, 4.0, 7.0]);

    req.record_start_index = 2;
    assert_eq!(run(&req).as_slice().unwrap(), &[-3.0, 4.0, 7.0]);

    let mut initial = Array3::zeros([8, 8, 8]);
    initial[point] = 13.0;
    req.grid_source.p0 = Some(initial);
    req.record_start_index = 1;
    assert_eq!(run(&req).as_slice().unwrap(), &[13.0, 2.0, -3.0, 4.0]);

    req.record_start_index = 2;
    assert_eq!(run(&req).as_slice().unwrap(), &[2.0, -3.0, 4.0]);
}

#[cfg(not(feature = "gpu"))]
#[test]
fn gpu_selection_without_feature_returns_feature_error() {
    let grid = Grid::new(8, 8, 8, 1.0e-3, 1.0e-3, 1.0e-3).expect("valid test grid");
    let medium = HomogeneousMedium::from_minimal(1000.0, 1500.0, &grid);
    let request = gpu_request(&grid, &medium);

    let error = SimulationRunner::run(&request, Vec::new())
        .expect_err("GPU solver selection must not silently dispatch CPU PSTD");

    assert_eq!(
        error.to_string(),
        "Feature not available: FftBackend::Hephaestus requires the `gpu` Cargo feature"
    );
}

/// The refusal names no FFT backend: it holds for every `FftBackend`.
#[test]
fn hybrid_rejects_hephaestus_instead_of_running_cpu() {
    let grid = Grid::new(8, 8, 8, 1.0e-3, 1.0e-3, 1.0e-3).expect("valid test grid");
    let medium = HomogeneousMedium::from_minimal(1000.0, 1500.0, &grid);
    let mut request = gpu_request(&grid, &medium);
    request.solver_type = SolverType::Hybrid;

    let error = SimulationRunner::run(&request, Vec::new())
        .expect_err("Hybrid must not silently ignore the selected FFT backend");

    assert_eq!(error.to_string(), HYBRID_REFUSAL);
}

/// The request of `leto_selection_runs_the_request_the_refusals_start_from`
/// changed only in its solver: the PSTD dispatch answers it with a record,
/// so a Hybrid selection handed to that dispatch fails this test.
#[test]
fn hybrid_selection_is_refused_instead_of_answered_by_pstd() {
    let grid = Grid::new(8, 8, 8, 1.0e-3, 1.0e-3, 1.0e-3).expect("valid test grid");
    let medium = HomogeneousMedium::from_minimal(1000.0, 1500.0, &grid);
    let mut request = leto_request(&grid, &medium);
    request.solver_type = SolverType::Hybrid;

    let error = SimulationRunner::run(&request, Vec::new())
        .expect_err("the PSTD dispatch must not answer a Hybrid request");

    assert_eq!(error.to_string(), HYBRID_REFUSAL);
}

#[test]
fn elastic_pstd_rejects_hephaestus_instead_of_running_cpu() {
    let grid = Grid::new(8, 8, 8, 1.0e-3, 1.0e-3, 1.0e-3).expect("valid test grid");
    let medium = HomogeneousMedium::from_minimal(1000.0, 1500.0, &grid);
    let mut request = gpu_request(&grid, &medium);
    request.solver_type = SolverType::ElasticPSTD;

    let error = SimulationRunner::run(&request, Vec::new())
        .expect_err("ElasticPSTD must not silently ignore the selected FFT backend");

    assert_eq!(
        error.to_string(),
        "Feature not available: ElasticPSTD does not yet support FftBackend::Hephaestus"
    );
}

#[cfg(feature = "gpu")]
mod gpu;

#[test]
fn prepared_ct_acoustic_run_consumes_heterogeneous_material() {
    use aequitas::systems::si::quantities::ReciprocalLength;
    use kwavers_core::constants::hu_mapping::CranialHuProfile;
    use kwavers_physics::acoustics::transcranial::treatment_planning::{
        TranscranialTargetShape, TranscranialTargetVolume, TranscranialTransducerSpecification,
        TreatmentPlanner,
    };
    use leto::Array3;

    let grid = Grid::new(8, 8, 8, 1e-3, 1e-3, 1e-3).expect("grid");
    let baseline = HomogeneousMedium::from_minimal(1000.0, 1500.0, &grid);
    let mut points = *CranialHuProfile::default().points();
    for point in &mut points {
        point.properties.reference_loss = ReciprocalLength::from_base(0.0);
    }
    let calibration = CranialHuProfile::new(points).expect("lossless test calibration");
    let target = TranscranialTargetVolume {
        center: [0.004, 0.004, 0.004],
        dimensions: [0.001, 0.001, 0.001],
        shape: TranscranialTargetShape::Ellipsoidal,
        priority: 1,
        max_temperature: 40.0,
        required_intensity: 1.0,
    };
    let spec = TranscranialTransducerSpecification {
        num_elements: 4,
        focal_distance: 2.0,
        radius: 2.0,
        ..TranscranialTransducerSpecification::default()
    };
    let water = Array3::from_elem([8, 8, 8], 0.0);
    let mut skull = water.clone();
    for i in 0..8 {
        for j in 0..8 {
            skull[[i, j, 5]] = 1500.0;
        }
    }
    let run = |ct: &Array3<f64>| {
        let planner =
            TreatmentPlanner::with_calibration(&grid, ct, calibration).expect("calibrated CT");
        let plan = planner
            .prepare_acoustic_plan(std::slice::from_ref(&target), &spec)
            .expect("prepared inputs");
        let mut req = dirichlet_source_request(&grid, &baseline, FftBackend::Leto);
        req.dt = 5e-8;
        SimulationRunner::run_prepared_ct_acoustic(&plan, req, Vec::new())
            .expect("heterogeneous acoustic run")
            .sensor_data
    };
    let a = run(&water);
    let b = run(&skull);
    assert_eq!(a.shape(), b.shape());
    assert!(a.iter().chain(b.iter()).all(|v| v.is_finite()));
    assert!(
        a.iter().zip(b.iter()).any(|(x, y)| (x - y).abs() > 1e-8),
        "the prepared CT must affect the actual recorded pressure field"
    );
}

#[test]
fn sensor_directivity_rejects_unsupported_solvers_and_3d_but_runs_2d_pstd() {
    use aequitas::systems::si::quantities::Angle;
    use kwavers_core::error::KwaversError;
    use kwavers_receiver::SensorDirectivity;

    let dir = vec![SensorDirectivity::gradient(Angle::from_base(0.0)).expect("valid angle")];

    // 3D grid rejected by Leto PSTD
    let grid_3d = Grid::new(8, 8, 8, 1.0e-3, 1.0e-3, 1.0e-3).expect("3D grid");
    let medium_3d = HomogeneousMedium::from_minimal(1000.0, 1500.0, &grid_3d);
    let mut mask_3d = leto::Array3::from_elem([8, 8, 8], false);
    mask_3d[[4, 4, 4]] = true;
    let mut req_3d = leto_request(&grid_3d, &medium_3d);
    req_3d.sensor_mask = Some(mask_3d.clone());
    req_3d.sensor_directivity = Some(dir.clone());
    let err = SimulationRunner::run(&req_3d, Vec::new()).expect_err("3D PSTD must reject");
    assert!(
        matches!(err, KwaversError::FeatureNotAvailable(ref m) if m.contains("nz == 1")),
        "unexpected error for 3D PSTD: {err:?}"
    );

    // Unsupported solver (FDTD) rejected
    let mut req_fdtd = req_3d;
    req_fdtd.solver_type = SolverType::FDTD;
    let err = SimulationRunner::run(&req_fdtd, Vec::new()).expect_err("FDTD must reject");
    assert!(
        matches!(err, KwaversError::FeatureNotAvailable(ref m) if m.contains("Leto PSTD")),
        "unexpected error for FDTD: {err:?}"
    );

    // Unsupported backend (Hephaestus) rejected
    let mut req_gpu = gpu_request(&grid_3d, &medium_3d);
    req_gpu.sensor_mask = Some(mask_3d);
    req_gpu.sensor_directivity = Some(dir.clone());
    let err = SimulationRunner::run(&req_gpu, Vec::new()).expect_err("Hephaestus must reject");
    assert!(
        matches!(err, KwaversError::FeatureNotAvailable(ref m) if m.contains("Leto PSTD")),
        "unexpected error for Hephaestus: {err:?}"
    );

    // 2D Leto PSTD baseline (omnidirectional), gradient, and pressure runs
    let grid_2d = Grid::new(16, 16, 1, 1.0e-3, 1.0e-3, 1.0e-3).expect("2D grid");
    let medium_2d = HomogeneousMedium::from_minimal(1000.0, 1500.0, &grid_2d);
    let mut mask_2d = leto::Array3::from_elem([16, 16, 1], false);
    mask_2d[[10, 8, 0]] = true;
    let mut p0 = leto::Array3::zeros([16, 16, 1]);
    p0[[6, 8, 0]] = 1.0;

    let mut req_omni = gpu_request(&grid_2d, &medium_2d);
    req_omni.fft_backend = FftBackend::Leto;
    req_omni.time_steps = 8;
    req_omni.sensor_mask = Some(mask_2d.clone());
    req_omni.grid_source = GridSource {
        p0: Some(p0.clone()),
        ..GridSource::new_empty()
    };
    let res_omni = SimulationRunner::run(&req_omni, Vec::new()).expect("2D omni must succeed");

    // Axisymmetric 2D Leto PSTD rejected
    let mut req_axi = gpu_request(&grid_2d, &medium_2d);
    req_axi.fft_backend = FftBackend::Leto;
    req_axi.axisymmetric = true;
    req_axi.time_steps = 4;
    req_axi.sensor_mask = Some(mask_2d.clone());
    req_axi.sensor_directivity = Some(dir.clone());
    let err = SimulationRunner::run(&req_axi, Vec::new()).expect_err("axisymmetric must reject");
    assert!(
        matches!(err, KwaversError::FeatureNotAvailable(ref m) if m.contains("Cartesian Leto PSTD")),
        "unexpected error for axisymmetric: {err:?}"
    );

    // 2D Leto PSTD with gradient directivity succeeds and differs from omni
    let mut req_grad = gpu_request(&grid_2d, &medium_2d);
    req_grad.fft_backend = FftBackend::Leto;
    req_grad.time_steps = 8;
    req_grad.sensor_mask = Some(mask_2d.clone());
    req_grad.grid_source = GridSource {
        p0: Some(p0.clone()),
        ..GridSource::new_empty()
    };
    req_grad.sensor_directivity = Some(dir);
    let res_grad = SimulationRunner::run(&req_grad, Vec::new()).expect("2D gradient must succeed");
    assert_eq!(res_grad.sensor_data.shape()[0], 1);
    assert!(res_grad.sensor_data.iter().all(|v| v.is_finite()));
    assert!(
        res_grad
            .sensor_data
            .iter()
            .zip(res_omni.sensor_data.iter())
            .any(|(a, b)| (a - b).abs() > 1e-8),
        "gradient directivity must alter recorded pressure relative to omnidirectional"
    );

    // 2D Leto PSTD with pressure directivity succeeds and differs from omni
    let pressure_dir = vec![SensorDirectivity::pressure(
        Angle::from_base(0.0),
        aequitas::systems::si::quantities::Length::from_base(4.0e-3),
    )
    .expect("valid pressure directivity")];
    let mut req_press = gpu_request(&grid_2d, &medium_2d);
    req_press.fft_backend = FftBackend::Leto;
    req_press.time_steps = 8;
    req_press.sensor_mask = Some(mask_2d);
    req_press.grid_source = GridSource {
        p0: Some(p0),
        ..GridSource::new_empty()
    };
    req_press.sensor_directivity = Some(pressure_dir);
    let res_press =
        SimulationRunner::run(&req_press, Vec::new()).expect("2D pressure must succeed");
    assert_eq!(res_press.sensor_data.shape()[0], 1);
    assert!(res_press.sensor_data.iter().all(|v| v.is_finite()));
    assert!(
        res_press
            .sensor_data
            .iter()
            .zip(res_omni.sensor_data.iter())
            .any(|(a, b)| (a - b).abs() > 1e-8),
        "pressure directivity must alter recorded pressure relative to omnidirectional"
    );
}
