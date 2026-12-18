//! Integration tests for photoacoustic reconstruction filters
//!
//! Tests extracted from filters module to maintain GRASP compliance (<500 lines/module).

use kwavers_solver::reconstruction::photoacoustic::{
    Filters, PhotoacousticAlgorithm, ReconstructionPhotoacousticConfig,
};
use kwavers_solver::reconstruction::ReconstructionFilterType;
use leto::Array2;
use std::f64::consts::PI;

/// Helper to create test configuration
fn create_test_config() -> ReconstructionPhotoacousticConfig {
    ReconstructionPhotoacousticConfig {
        algorithm: PhotoacousticAlgorithm::FilteredBackProjection,
        sensor_positions: vec![[0.0, 0.0, 0.0]],
        grid_size: [64, 64, 64],
        grid_spacing: [1e-4, 1e-4, 1e-4],
        sound_speed: 1500.0,
        sampling_frequency: 1e6,
        envelope_detection: false,
        bandpass_filter: None,
        regularization_parameter: 0.01,
    }
}

/// Apodized ramp `H(f) = |f|/f_N · w(|f|/f_N)` with the window a function of
/// `|f|` peaked at DC (Kak & Slaney 1988, ch. 3, Eq. 43). In FFT order bin
/// `n/2` is Nyquist, not DC, and bins `i` and `n - i` share one `|f|`.
fn check_apodized_ramp(filter: &ReconstructionFilterType, nyquist_window: f64) {
    let n = 128;
    assert_eq!(filter.bin_response(0, n), 0.0, "{filter:?} DC gain");
    for i in 1..n {
        assert_eq!(filter.bin_response(i, n), filter.bin_response(n - i, n));
        assert!(filter.bin_response(i, n) >= 0.0);
    }
    let ram_lak = ReconstructionFilterType::RamLak;
    // Window ~1 at low frequency, window edge at Nyquist.
    assert!(filter.bin_response(1, n) / ram_lak.bin_response(1, n) > 0.999);
    assert!((filter.bin_response(n / 2, n) - nyquist_window).abs() < 1e-12);
    assert!(filter.bin_response(3 * n / 8, n) < ram_lak.bin_response(3 * n / 8, n));
}

#[test]
fn test_hamming_filter_creation() {
    check_apodized_ramp(&ReconstructionFilterType::Hamming, 0.08);
}

#[test]
fn test_hann_filter_creation() {
    check_apodized_ramp(&ReconstructionFilterType::Hann, 0.0);
}

#[test]
fn test_apply_hamming_filter() {
    let config = create_test_config();
    let mut filters = Filters::new(&config);
    filters.set_filter_type(ReconstructionFilterType::Hamming);

    // Create test data with known frequency content
    let n_samples = 64;
    let n_sensors = 4;
    let mut data = Array2::zeros((n_samples, n_sensors));

    // Fill with a simple sine wave
    for i in 0..n_samples {
        let t = i as f64;
        for j in 0..n_sensors {
            data[[i, j]] = (2.0 * PI * t / 8.0).sin();
        }
    }

    // Apply Hamming filter
    let filtered = filters
        .apply_fbp_filter(&data)
        .expect("Hamming filter should apply successfully");
    assert_eq!(
        filtered.shape(),
        data.shape(),
        "Output dimensions should match input"
    );
}

#[test]
fn test_apply_hann_filter() {
    let config = create_test_config();
    let mut filters = Filters::new(&config);
    filters.set_filter_type(ReconstructionFilterType::Hann);

    // Create test data
    let n_samples = 64;
    let n_sensors = 4;
    let mut data = Array2::zeros((n_samples, n_sensors));

    // Fill with a simple sine wave
    for i in 0..n_samples {
        let t = i as f64;
        for j in 0..n_sensors {
            data[[i, j]] = (2.0 * PI * t / 8.0).sin();
        }
    }

    // Apply Hann filter
    let filtered = filters
        .apply_fbp_filter(&data)
        .expect("Hann filter should apply successfully");
    assert_eq!(
        filtered.shape(),
        data.shape(),
        "Output dimensions should match input"
    );
}

#[test]
fn test_none_filter_no_change() {
    let config = create_test_config();
    let mut filters = Filters::new(&config);
    filters.set_filter_type(ReconstructionFilterType::None);

    // Create test data
    let n_samples = 32;
    let n_sensors = 2;
    let mut data = Array2::zeros((n_samples, n_sensors));

    // Fill with known values
    for i in 0..n_samples {
        for j in 0..n_sensors {
            data[[i, j]] = (i + j) as f64;
        }
    }

    // Apply None filter - should return unchanged data
    let filtered = filters
        .apply_fbp_filter(&data)
        .expect("None filter should apply successfully");

    // Verify data is unchanged
    for i in 0..n_samples {
        for j in 0..n_sensors {
            assert_eq!(
                filtered[[i, j]],
                data[[i, j]],
                "None filter should not modify data"
            );
        }
    }
}

#[test]
fn test_filter_type_exhaustive() {
    // This test ensures all FilterType variants are handled
    let config = create_test_config();
    let mut filters = Filters::new(&config);

    let data = Array2::from_elem((32, 2), 1.0);

    // Test each filter type
    let filter_types = [
        ReconstructionFilterType::RamLak,
        ReconstructionFilterType::SheppLogan,
        ReconstructionFilterType::Cosine,
        ReconstructionFilterType::Hamming,
        ReconstructionFilterType::Hann,
        ReconstructionFilterType::None,
    ];

    for filter_type in &filter_types {
        filters.set_filter_type(filter_type.clone());
        filters.apply_fbp_filter(&data).unwrap_or_else(|e| {
            panic!("Filter type {filter_type:?} should apply successfully: {e:?}")
        });
    }
}

#[test]
fn test_filter_window_properties() {
    // Hann: nu * 0.5 (1 + cos(pi nu)); Hamming: nu * (0.54 + 0.46 cos(pi nu)).
    let n = 64;
    let nu = 0.5;
    let bin = n / 4; // |f| = f_N / 2
    let hann = ReconstructionFilterType::Hann.bin_response(bin, n);
    let hamming = ReconstructionFilterType::Hamming.bin_response(bin, n);
    assert!((hann - nu * 0.5 * (1.0 + (PI * nu).cos())).abs() < 1e-12);
    assert!((hamming - nu * (0.54 + 0.46 * (PI * nu).cos())).abs() < 1e-12);
}
