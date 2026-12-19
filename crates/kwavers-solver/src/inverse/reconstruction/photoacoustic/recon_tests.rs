//! End-to-end source localization for the time-of-flight solvers
//! (kwavers#1450 model-based, kwavers#1452 SIRT/ART/OSEM).
//!
//! The record is the analytic pressure of a Gaussian initial pressure
//! `p₀ = exp(−|r − r_c|²/2σ²)` at distance `R` from a point sensor:
//! `p(R, t) = [(R − ct)·e^{−(R−ct)²/2σ²} + (R + ct)·e^{−(R+ct)²/2σ²}] / (2R)`,
//! the time derivative over `c²` of its spherical projection
//! `(cσ²/2R)[e^{−(R−ct)²/2σ²} − e^{−(R+ct)²/2σ²}]` (Poisson solution, Xu &
//! Wang 2005, Eq. 2). It is computed from physical positions alone,
//! independently of the operator under test, on a non-unit, anisotropic grid.

use super::*;
use crate::reconstruction::{ReconstructionConfig, Reconstructor};
use kwavers_grid::Grid;
use leto::Array3;

const C: f64 = 1500.0;
const FS: f64 = 4.0e7;
const N_TIME: usize = 80;
const DIMS: [usize; 3] = [9, 7, 1];
const SPACING: [f64; 3] = [1.0e-4, 1.5e-4, 1.0e-4];
const SOURCE_VOXEL: [usize; 2] = [6, 2];

fn ring(origin: [f64; 3]) -> Vec<[f64; 3]> {
    let centre = [origin[0] + 4.0e-4, origin[1] + 4.5e-4, origin[2]];
    (0..16)
        .map(|s| {
            let phi = std::f64::consts::TAU * s as f64 / 16.0;
            [
                centre[0] + 1.5e-3 * phi.cos(),
                centre[1] + 1.5e-3 * phi.sin(),
                centre[2],
            ]
        })
        .collect()
}

/// `[n_time, n_sensors]` record of a Gaussian centred on `SOURCE_VOXEL`.
fn gaussian_record(origin: [f64; 3], sensors: &[[f64; 3]]) -> Array2<f64> {
    let two_sigma_sq = 2.0 * 7.0e-5_f64.powi(2);
    let centre = [
        origin[0] + SOURCE_VOXEL[0] as f64 * SPACING[0],
        origin[1] + SOURCE_VOXEL[1] as f64 * SPACING[1],
        origin[2],
    ];
    Array2::from_shape_fn([N_TIME, sensors.len()], |[t, s]| {
        let p = sensors[s];
        let r =
            ((p[0] - centre[0]).powi(2) + (p[1] - centre[1]).powi(2) + (p[2] - centre[2]).powi(2))
                .sqrt();
        let ct = C * t as f64 / FS;
        let lobe = |x: f64| x * (-x * x / two_sigma_sq).exp();
        (lobe(r - ct) + lobe(r + ct)) / (2.0 * r)
    })
}

fn config(
    algorithm: PhotoacousticAlgorithm,
    sensors: &[[f64; 3]],
) -> ReconstructionPhotoacousticConfig {
    ReconstructionPhotoacousticConfig {
        algorithm,
        sensor_positions: sensors.to_vec(),
        grid_size: DIMS,
        grid_spacing: SPACING,
        sound_speed: C,
        sampling_frequency: FS,
        envelope_detection: false,
        bandpass_filter: None,
        regularization_parameter: 0.0,
    }
}

fn peak(volume: &Array3<f64>) -> [usize; 2] {
    let mut best = (f64::NEG_INFINITY, [0, 0]);
    for i in 0..DIMS[0] {
        for j in 0..DIMS[1] {
            if volume[[i, j, 0]] > best.0 {
                best = (volume[[i, j, 0]], [i, j]);
            }
        }
    }
    assert!(best.0 > 0.0, "no positive reconstruction: {volume:?}");
    best.1
}

#[test]
fn model_based_locates_a_point_source_on_a_physical_grid() {
    let sensors = ring([0.0; 3]);
    let record = gaussian_record([0.0; 3], &sensors);
    // A vanishing TV weight: the minimum-residual solution of the model.
    let mut config = config(PhotoacousticAlgorithm::ModelBased, &sensors);
    config.regularization_parameter = 1.0e-12;
    let solver = PhotoacousticReconstructor::new(config);
    let volume = solver
        .model_based_reconstruction(record.view(), &sensors)
        .unwrap();
    assert_eq!(peak(&volume), SOURCE_VOXEL);
}

/// Regularization 0 takes the truncated-SVD path; it must reconstruct the
/// source, not `k` copies of the dominant singular vector (kwavers#1450).
#[test]
fn unregularized_model_based_locates_a_point_source() {
    let sensors = ring([0.0; 3]);
    let record = gaussian_record([0.0; 3], &sensors);
    let solver =
        PhotoacousticReconstructor::new(config(PhotoacousticAlgorithm::ModelBased, &sensors));
    let volume = solver
        .model_based_reconstruction(record.view(), &sensors)
        .unwrap();
    assert_eq!(peak(&volume), SOURCE_VOXEL);
}

#[test]
fn art_and_sirt_locate_a_point_source_from_the_time_resolved_record() {
    let sensors = ring([0.0; 3]);
    let record = gaussian_record([0.0; 3], &sensors);
    // Normalized SIRT and Kaczmarz ART both admit unit relaxation.
    for algorithm in [IterativeAlgorithm::ART, IterativeAlgorithm::SIRT] {
        let relaxation_factor = 1.0;
        let algorithm = PhotoacousticAlgorithm::Iterative {
            algorithm,
            iterations: 50,
            relaxation_factor,
        };
        let solver = PhotoacousticReconstructor::new(config(algorithm, &sensors));
        let volume = solver
            .iterative_reconstruction(record.view(), &sensors, DIMS)
            .unwrap();
        let [i, j] = peak(&volume);
        assert!(i.abs_diff(SOURCE_VOXEL[0]) <= 1 && j.abs_diff(SOURCE_VOXEL[1]) <= 1);
    }
}

#[test]
fn trait_route_honours_sensor_major_records_and_grid_origin() {
    let origin = [-3.0e-4, 2.0e-4, 0.0];
    let sensors = ring(origin);
    let time_major = gaussian_record(origin, &sensors);
    let sensor_major = Array2::from_shape_fn([sensors.len(), N_TIME], |[s, t]| time_major[[t, s]]);
    let mut grid = Grid::new(
        DIMS[0], DIMS[1], DIMS[2], SPACING[0], SPACING[1], SPACING[2],
    )
    .unwrap();
    grid.origin = origin;
    let general = ReconstructionConfig {
        sound_speed: C,
        sampling_frequency: FS,
        ..ReconstructionConfig::default()
    };
    let mut config = config(PhotoacousticAlgorithm::ModelBased, &sensors);
    config.regularization_parameter = 1.0e-12;
    let solver = PhotoacousticReconstructor::new(config);
    let volume = solver
        .reconstruct(&sensor_major, &sensors, &grid, &general)
        .unwrap();
    assert_eq!(peak(&volume), SOURCE_VOXEL);
}

#[test]
fn mismatched_record_is_an_error_not_a_panic() {
    let sensors = ring([0.0; 3]);
    let solver =
        PhotoacousticReconstructor::new(config(PhotoacousticAlgorithm::ModelBased, &sensors));
    let wrong = Array2::zeros([N_TIME, sensors.len() - 1]);
    assert!(solver
        .model_based_reconstruction(wrong.view(), &sensors)
        .is_err());
    assert!(solver
        .iterative_reconstruction(wrong.view(), &sensors, DIMS)
        .is_err());
}

#[test]
fn osem_public_routes_reconstruct_integer_arrivals() {
    let positions = [[-1.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
    let grid = Grid::new(2, 1, 1, 1.0, 1.0, 1.0).unwrap();
    let four_pi = 4.0 * std::f64::consts::PI;
    // Independent spherical projection: each voxel has one integer arrival
    // per sensor. Invert the trapezoid recurrence to obtain signed pressure.
    let integrated = [
        [2.0 / four_pi, 4.0 / (2.0 * four_pi)],
        [4.0 / four_pi, 2.0 / (2.0 * four_pi)],
    ];
    let time_major = Array2::from_shape_fn([3, 2], |[t, s]| match t {
        0 => 0.0,
        1 => 2.0 * integrated[s][0],
        _ => 2.0 * (integrated[s][1] - integrated[s][0]) - 2.0 * integrated[s][0],
    });
    let sensor_major = Array2::from_shape_fn([2, 3], |[s, t]| time_major[[t, s]]);
    for subsets in [1, 2] {
        let mut config = config(
            PhotoacousticAlgorithm::Iterative {
                algorithm: IterativeAlgorithm::OSEM { subsets },
                iterations: 1,
                relaxation_factor: 1.0,
            },
            &positions,
        );
        config.grid_size = [2, 1, 1];
        config.grid_spacing = [1.0; 3];
        config.sound_speed = 1.0;
        config.sampling_frequency = 1.0;
        let solver = PhotoacousticReconstructor::new(config);
        let a = solver
            .iterative_reconstruction(time_major.view(), &positions, [2, 1, 1])
            .unwrap();
        let general = ReconstructionConfig {
            sound_speed: 1.0,
            sampling_frequency: 1.0,
            ..ReconstructionConfig::default()
        };
        let b = solver
            .reconstruct(&sensor_major, &positions, &grid, &general)
            .unwrap();
        for (actual, expected) in a.iter().zip([2.0, 4.0]) {
            assert!((actual - expected).abs() < 1e-12);
        }
        assert_eq!(a, b);
    }
}

/// kwavers#1522: SIRT and ART stopped after `iterations` sweeps and returned
/// the image as if it were the solution. Two sweeps cannot reconstruct the
/// 63-voxel Gaussian, so both must report budget exhaustion while keeping
/// exactly the image the estimate-only API returns; a zero budget has no
/// measured residual at all.
#[test]
fn sweeps_report_budget_exhaustion_and_keep_the_capped_image() {
    let sensors = ring([0.0; 3]);
    let record = gaussian_record([0.0; 3], &sensors);
    for algorithm in [IterativeAlgorithm::ART, IterativeAlgorithm::SIRT] {
        for iterations in [0, 2] {
            let algorithm = PhotoacousticAlgorithm::Iterative {
                algorithm: algorithm.clone(),
                iterations,
                relaxation_factor: 1.0,
            };
            let solver = PhotoacousticReconstructor::new(config(algorithm, &sensors));
            let (volume, report) = solver
                .iterative_reconstruction_with_report(record.view(), &sensors, DIMS)
                .unwrap();
            assert_eq!(report.termination, Termination::MaxIterations, "{report:?}");
            assert_eq!(report.iterations, iterations);
            assert!(
                report.residual.relative_sweep_change().unwrap() > 1e-8,
                "{report:?}"
            );
            let estimate = solver
                .iterative_reconstruction(record.view(), &sensors, DIMS)
                .unwrap();
            assert_eq!(volume, estimate);
        }
    }
}

/// Every voxel of the integer-arrival phantom below has one arrival per
/// sensor, so ART, SIRT and OSEM reach the independent solution [2, 4] in
/// one sweep and the next sweep certifies the fixed point. Zero data are a
/// fixed point of the zero initial estimate of ART and SIRT.
#[test]
fn sweeps_report_convergence_and_initial_fixed_points() {
    let positions = [[-1.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
    let four_pi = 4.0 * std::f64::consts::PI;
    // The same record as `osem_public_routes_reconstruct_integer_arrivals`.
    let integrated = [
        [2.0 / four_pi, 4.0 / (2.0 * four_pi)],
        [4.0 / four_pi, 2.0 / (2.0 * four_pi)],
    ];
    let record = Array2::from_shape_fn([3, 2], |[t, s]| match t {
        0 => 0.0,
        1 => 2.0 * integrated[s][0],
        _ => 2.0 * (integrated[s][1] - integrated[s][0]) - 2.0 * integrated[s][0],
    });
    let solver = |algorithm| {
        let mut config = config(
            PhotoacousticAlgorithm::Iterative {
                algorithm,
                iterations: 50,
                relaxation_factor: 1.0,
            },
            &positions,
        );
        config.grid_size = [2, 1, 1];
        config.grid_spacing = [1.0; 3];
        config.sound_speed = 1.0;
        config.sampling_frequency = 1.0;
        PhotoacousticReconstructor::new(config)
    };
    for algorithm in [
        IterativeAlgorithm::ART,
        IterativeAlgorithm::SIRT,
        IterativeAlgorithm::OSEM { subsets: 1 },
        IterativeAlgorithm::OSEM { subsets: 2 },
    ] {
        let (volume, report) = solver(algorithm.clone())
            .iterative_reconstruction_with_report(record.view(), &positions, [2, 1, 1])
            .unwrap();
        assert_eq!(report.termination, Termination::Converged, "{report:?}");
        assert_eq!(report.iterations, 2, "{algorithm:?}");
        assert!(report.residual.relative_sweep_change().unwrap() <= 1e-8);
        for (actual, expected) in volume.iter().zip([2.0, 4.0]) {
            assert!((actual - expected).abs() < 1e-12, "{algorithm:?}");
        }
        if !matches!(algorithm, IterativeAlgorithm::OSEM { .. }) {
            let (volume, report) = solver(algorithm)
                .iterative_reconstruction_with_report(
                    Array2::zeros([3, 2]).view(),
                    &positions,
                    [2, 1, 1],
                )
                .unwrap();
            assert_eq!(report.termination, Termination::InitialResidual);
            assert_eq!(
                (report.iterations, report.residual.relative_sweep_change()),
                (1, Some(0.0))
            );
            assert!(volume.iter().all(|&value| value == 0.0));
        }
    }
}
