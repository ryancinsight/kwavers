use super::processor::TDOAProcessor;
use super::types::TDOAConfig;
use crate::signal_processing::localization::LocalizationProcessor;
use kwavers_core::test_support::assert_invalid_input;

#[test]
fn test_tdoa_processor_creation() {
    let config = TDOAConfig::default();
    let _processor = TDOAProcessor::new(&config).unwrap();
}

#[test]
fn test_tdoa_insufficient_sensors() {
    let processor = TDOAProcessor::new(&TDOAConfig::default()).unwrap();
    let result = processor.localize(&[0.0], &[[0.0, 0.0, 0.0], [0.01, 0.0, 0.0]]);
    assert_invalid_input(result, "Need at least 4 sensors for 3D TDOA localization");
}

#[test]
fn test_tdoa_config_builder() {
    let config = TDOAConfig::default()
        .with_refinement_iterations(10)
        .with_convergence_tolerance(1e-8);

    assert_eq!(config.refinement_iterations, 10);
    assert_eq!(config.convergence_tolerance, 1e-8);
}

fn arrival_times(source: [f64; 3], sensors: &[[f64; 3]], c: f64) -> Vec<f64> {
    sensors
        .iter()
        .map(|sensor| {
            source
                .iter()
                .zip(sensor)
                .map(|(s, r)| (s - r).powi(2))
                .sum::<f64>()
                .sqrt()
                / c
        })
        .collect()
}

#[test]
fn recovers_3d_source_with_relative_delays_or_a_shared_clock_offset() {
    let config = TDOAConfig::default()
        .with_refinement_iterations(20)
        .with_convergence_tolerance(1.0e-11);
    let processor = TDOAProcessor::new(&config).unwrap();
    let sensors = [
        [0.0, 0.0, 0.0],
        [0.1, 0.0, 0.0],
        [0.0, 0.1, 0.0],
        [0.0, 0.0, 0.1],
        [0.1, 0.1, 0.1],
    ];
    let source = [0.03, 0.04, 0.05];
    let arrival = arrival_times(source, &sensors, config.config.sound_speed);
    for offset in [-arrival[0], 0.05] {
        let times: Vec<_> = arrival.iter().map(|t| t + offset).collect();
        let location = processor.localize(&times, &sensors).unwrap();
        for (actual, expected) in location.position.into_iter().zip(source) {
            assert!((actual - expected).abs() < 1.0e-7);
        }
        assert!(location.confidence > 0.999);
        assert!(location.uncertainty < 1.0e-7);
    }
}

#[test]
fn uses_receivers_beyond_the_first_sixteen() {
    let config = TDOAConfig::default()
        .with_refinement_iterations(32)
        .with_convergence_tolerance(1.0e-11);
    let processor = TDOAProcessor::new(&config).unwrap();
    // The first sixteen alone lie on one line and cannot identify the 3D source.
    let mut sensors: Vec<_> = (0..16)
        .map(|i| [0.01 * (f64::from(i) - 7.5), 0.0, 0.0])
        .collect();
    sensors.extend([[0.0, 0.08, 0.0], [0.0, 0.0, 0.09], [0.0, 0.09, 0.06]]);
    let source = [0.011, 0.026, 0.034];
    let arrivals = arrival_times(source, &sensors, config.config.sound_speed);

    let location = processor.localize(&arrivals, &sensors).unwrap();

    for (actual, expected) in location.position.into_iter().zip(source) {
        assert!((actual - expected).abs() < 1.0e-7);
    }
}
