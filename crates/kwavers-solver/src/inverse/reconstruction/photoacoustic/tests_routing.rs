//! Public sensor-major trait adapters must agree with direct time-major APIs.
use super::*;
use crate::reconstruction::{ReconstructionConfig, ReconstructionFilterType};
use kwavers_grid::Grid;

const DIMS: [usize; 3] = [4, 3, 2];
const SPACING: [f64; 3] = [0.5, 0.75, 0.5];
const SENSORS: [[f64; 3]; 4] = [
    [0.0, 0.0, 0.0],
    [0.5, 0.0, 0.0],
    [0.0, 0.75, 0.0],
    [0.5, 0.75, 0.0],
];

fn config(algorithm: PhotoacousticAlgorithm) -> ReconstructionPhotoacousticConfig {
    ReconstructionPhotoacousticConfig {
        algorithm,
        sensor_positions: SENSORS.to_vec(),
        grid_size: DIMS,
        grid_spacing: SPACING,
        sound_speed: 1.0,
        sampling_frequency: 4.0, // CFL = 0.5; valid for TR
        envelope_detection: false,
        bandpass_filter: None,
        regularization_parameter: 0.0,
    }
}

fn general() -> ReconstructionConfig {
    ReconstructionConfig {
        sound_speed: 1.0,
        sampling_frequency: 4.0,
        filter: ReconstructionFilterType::None,
        ..ReconstructionConfig::default()
    }
}

fn grid() -> Grid {
    Grid::new(
        DIMS[0], DIMS[1], DIMS[2], SPACING[0], SPACING[1], SPACING[2],
    )
    .unwrap()
}

fn record() -> (Array2<f64>, Array2<f64>) {
    let pressure = |t: usize, s: usize| ((t + 2 * s + 1) as f64).sin() * (s + 1) as f64;
    let time_sensor = Array2::from_shape_fn([12, SENSORS.len()], |[t, s]| pressure(t, s));
    let sensor_time = Array2::from_shape_fn([SENSORS.len(), 12], |[s, t]| pressure(t, s));
    (time_sensor, sensor_time)
}

fn assert_close(actual: &Array3<f64>, expected: &Array3<f64>) {
    assert_eq!(actual.shape(), DIMS);
    assert_eq!(actual.shape(), expected.shape());
    for (&a, &b) in actual.iter().zip(expected.iter()) {
        assert!(a.is_finite() && b.is_finite());
        eunomia::assert_close!(a, b, eunomia::Tol::Abs(1e-12 * b.abs().max(1.0)));
    }
}

#[test]
fn public_fbp_and_fourier_route_time_axis_and_caller_grid() {
    let (ts, st) = record();
    for algorithm in [
        PhotoacousticAlgorithm::FilteredBackProjection,
        PhotoacousticAlgorithm::FourierDomain,
    ] {
        let oracle = PhotoacousticReconstructor::new(config(algorithm.clone()));
        let direct = match &algorithm {
            PhotoacousticAlgorithm::FilteredBackProjection => {
                oracle.filtered_back_projection(ts.view(), &SENSORS)
            }
            _ => oracle.fourier_domain_reconstruction(ts.view(), &SENSORS),
        }
        .unwrap();

        // The trait receives a distinct caller grid rather than the saved
        // configuration's stale dimensions and spacing.
        let mut stale = config(algorithm);
        stale.grid_size = [8; 3];
        stale.grid_spacing = [1.0; 3];
        let solver = PhotoacousticReconstructor::new(stale);
        let actual = solver
            .reconstruct(&st, &SENSORS, &grid(), &general())
            .unwrap();
        assert_close(&actual, &direct);
        assert!(actual.iter().any(|v| v.abs() > 1e-12));
    }
}

#[test]
fn fourier_rejects_nonplanar_or_oblique_apertures_and_translated_grid() {
    let (ts, st) = record();
    let solver = PhotoacousticReconstructor::new(config(PhotoacousticAlgorithm::FourierDomain));
    let nonplanar = [
        [0.0, 0.0, 0.0],
        [0.5, 0.0, 0.0],
        [0.0, 0.75, 0.0],
        [0.0, 0.0, 0.5],
    ];
    let oblique = [
        [0.0, 0.0, 0.0],
        [0.5, 0.0, 0.5],
        [0.0, 0.75, 0.75],
        [0.5, 0.75, 1.25],
    ];
    for sensors in [nonplanar, oblique] {
        assert!(matches!(
            solver.fourier_domain_reconstruction(ts.view(), &sensors),
            Err(KwaversError::FeatureNotAvailable(_))
        ));
        assert!(matches!(
            solver.reconstruct(&st, &sensors, &grid(), &general()),
            Err(KwaversError::FeatureNotAvailable(_))
        ));
    }
    let mut translated = grid();
    translated.origin = [0.5, 0.0, 0.0];
    assert!(matches!(
        solver.reconstruct(&st, &SENSORS, &translated, &general()),
        Err(KwaversError::FeatureNotAvailable(_))
    ));
}

#[test]
fn spectral_adapters_reject_bad_record_shape_and_nonfinite_samples() {
    let wrong = Array2::zeros([SENSORS.len() - 1, 12]);
    let (_, mut nonfinite) = record();
    nonfinite[[0, 0]] = f64::NAN;
    for algorithm in [
        PhotoacousticAlgorithm::FilteredBackProjection,
        PhotoacousticAlgorithm::FourierDomain,
        PhotoacousticAlgorithm::PhotoacousticTimeReversal,
    ] {
        let solver = PhotoacousticReconstructor::new(config(algorithm));
        for bad in [&wrong, &nonfinite] {
            assert!(matches!(
                solver.reconstruct(bad, &SENSORS, &grid(), &general()),
                Err(KwaversError::InvalidInput(_))
            ));
        }
    }
}

#[test]
fn fbp_and_time_reversal_honor_translated_caller_grid() {
    let (ts, st) = record();
    let shift = [2.0, -3.0, 4.0];
    let translated_sensors = SENSORS.map(|p| [p[0] + shift[0], p[1] + shift[1], p[2] + shift[2]]);
    let mut translated = grid();
    translated.origin = shift;
    for algorithm in [
        PhotoacousticAlgorithm::FilteredBackProjection,
        PhotoacousticAlgorithm::PhotoacousticTimeReversal,
    ] {
        let oracle = PhotoacousticReconstructor::new(config(algorithm.clone()));
        let direct = match &algorithm {
            PhotoacousticAlgorithm::FilteredBackProjection => {
                oracle.filtered_back_projection(ts.view(), &SENSORS)
            }
            _ => oracle.time_reversal_reconstruction(ts.view(), &SENSORS, &grid()),
        }
        .unwrap();
        let mut stale = config(algorithm);
        stale.grid_size = [8; 3];
        stale.grid_spacing = [1.0; 3];
        let solver = PhotoacousticReconstructor::new(stale);
        let actual = solver
            .reconstruct(&st, &translated_sensors, &translated, &general())
            .unwrap();
        assert_close(&actual, &direct);
        assert!(actual.iter().any(|v| v.abs() > 1e-12));
    }
}
