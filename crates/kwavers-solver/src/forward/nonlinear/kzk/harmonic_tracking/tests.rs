use super::tracker::HarmonicTracker;
use super::types::{HarmonicAnalysis, HarmonicConfig};
use kwavers_core::constants::fundamental::{DENSITY_WATER_37C, SOUND_SPEED_WATER_37C};
use kwavers_core::constants::numerical::{MHZ_TO_HZ, MPA_TO_PA, TWO_PI};
use kwavers_core::test_support::assert_invalid_input;
use leto::Array1;

#[test]
fn test_harmonic_tracker_creation() {
    let config = HarmonicConfig::default();
    let _tracker = HarmonicTracker::new(config);
}

#[test]
fn test_pure_sinusoid_analysis() {
    let config = HarmonicConfig::default();
    let tracker = HarmonicTracker::new(config);

    let n = 1000;
    let dt = 1.0 / config.sampling_rate;
    let mut pressure = Array1::zeros([n]);

    for i in 0..n {
        let phase = TWO_PI * config.frequency * (i as f64) * dt;
        pressure[i] = 100.0 * phase.sin();
    }

    let analysis = tracker.analyze_harmonics(&pressure).unwrap();
    assert!(analysis.rms_total > 0.0);
    assert!(analysis.crest_factor > 1.0);
    assert!(analysis.thd < 10.0);
}

#[test]
fn test_harmonic_content_distorted_wave() {
    let config = HarmonicConfig::default();
    let tracker = HarmonicTracker::new(config);

    let n = 1000;
    let dt = 1.0 / config.sampling_rate;
    let mut pressure = Array1::zeros([n]);

    for i in 0..n {
        let phase = TWO_PI * config.frequency * (i as f64) * dt;
        pressure[i] = 100.0 * phase.sin() + 20.0 * (2.0 * phase).sin();
    }

    let analysis = tracker.analyze_harmonics(&pressure).unwrap();
    assert!(analysis.thd > 10.0);
    assert!(analysis.energy_ratio > 0.0);
}

#[test]
fn test_shock_distance_prediction() {
    let config = HarmonicConfig::default();
    let tracker = HarmonicTracker::new(config);

    let distance_1mpa = tracker.predict_shock_distance(MPA_TO_PA);
    let distance_10mpa = tracker.predict_shock_distance(10.0 * MPA_TO_PA);

    assert!(distance_10mpa.unwrap() < distance_1mpa.unwrap());
}

#[test]
fn shock_distance_uses_fubini_frequency_dependent_contract() {
    let config = HarmonicConfig {
        frequency: MHZ_TO_HZ,
        b_a: 3.5,
        ..HarmonicConfig::default()
    };
    let tracker = HarmonicTracker::new(config);
    let pressure_amplitude = MPA_TO_PA;

    let (rho0, c0) = (config.rho0, config.c0);
    let beta = 1.0 + config.b_a / 2.0;
    let omega0 = TWO_PI * config.frequency;
    let expected = rho0 * c0.powi(3) / (beta * omega0 * pressure_amplitude);

    let distance = tracker.predict_shock_distance(pressure_amplitude).unwrap();

    assert!((distance - expected).abs() <= 1.0e-12 * expected);
}

#[test]
fn test_history_management() {
    let config = HarmonicConfig::default();
    let mut tracker = HarmonicTracker::new(config);

    let analysis = HarmonicAnalysis {
        thd: 5.0,
        ..Default::default()
    };

    tracker.record_analysis(analysis);
    assert_eq!(tracker.history().len(), 1);
    assert_eq!(tracker.history()[0].thd, 5.0);

    tracker.clear_history();
    assert_eq!(tracker.history().len(), 0);
}

#[test]
fn test_config_validation() {
    let config = HarmonicConfig::default();
    assert!(config.frequency > 0.0);
    assert!(config.max_harmonic > 0);
    assert!(config.b_a > 0.0);
}

#[test]
fn test_empty_pressure_handling() {
    let config = HarmonicConfig::default();
    let tracker = HarmonicTracker::new(config);
    let empty_pressure = Array1::zeros([0]);

    let result = tracker.analyze_harmonics(&empty_pressure);
    assert_invalid_input(result, "Pressure array is empty");
}

/// #1428 regression: one-sided harmonic amplitudes, RMS and the Fubini shock
/// distance for `p = A·cos(ωt) + A₂·sin(2ωt)` over 100 whole periods.
///
/// The single-bin DFT of a sinusoid of amplitude A over whole periods is
/// A·N/2, so the amplitude is 2|Σ|/N and the RMS is A/√2. The plane-wave
/// shock distance x̄ = ρ₀c₀³/(βωp₀) takes the peak amplitude p₀ = A
/// (Hamilton & Blackstock 1998 §4.3, eq. 4.3.5).
#[test]
fn harmonic_amplitudes_are_one_sided_peak_values() {
    let config = HarmonicConfig {
        frequency: MHZ_TO_HZ,
        sampling_rate: 50.0 * MHZ_TO_HZ,
        b_a: 5.0,
        max_harmonic: 3,
        ..HarmonicConfig::default()
    };
    let tracker = HarmonicTracker::new(config);
    let amplitude = MPA_TO_PA;
    let second = 0.25 * MPA_TO_PA;
    let n = 5000;
    let dt = 1.0 / config.sampling_rate;
    let mut pressure = Array1::zeros([n]);
    for i in 0..n {
        let phase = TWO_PI * config.frequency * i as f64 * dt;
        pressure[i] = amplitude * phase.cos() + second * (2.0 * phase).sin();
    }

    let analysis = tracker.analyze_harmonics(&pressure).expect("analysis");

    let rel = |got: f64, want: f64| (got - want).abs() / want;
    assert!(rel(analysis.amplitudes[0], amplitude) < 1e-9);
    assert!(rel(analysis.amplitudes[1], second) < 1e-9);
    assert!(analysis.amplitudes[2] < 1e-6 * amplitude);
    assert!(rel(analysis.rms_fundamental, amplitude / 2.0_f64.sqrt()) < 1e-9);

    let (rho0, c0) = (config.rho0, config.c0);
    let beta = 1.0 + config.b_a / 2.0;
    let expected = rho0 * c0.powi(3) / (beta * TWO_PI * config.frequency * amplitude);
    let predicted = analysis.predicted_shock_distance.expect("shock distance");
    assert!(rel(predicted, expected) < 1e-9, "{predicted} vs {expected}");
}

/// The default B/A is water's B/A (≈ 5), not water's β (= 3.5).
#[test]
fn default_b_over_a_is_water_ratio_not_beta() {
    let config = HarmonicConfig::default();
    assert_eq!(
        config.b_a,
        kwavers_core::constants::tissue_acoustics::B_OVER_A_WATER_37C
    );
}

/// #1842: the default medium is one consistent state (water at 37 °C), not
/// water's density paired with soft tissue's 1540 m/s.
#[test]
fn default_medium_is_one_water_state() {
    let config = HarmonicConfig::default();
    assert_eq!(config.c0, SOUND_SPEED_WATER_37C);
    assert_eq!(config.rho0, DENSITY_WATER_37C);
}

/// #1842: the shock distance x̄ = ρ₀c₀³/(βωp₀) (Hamilton & Blackstock 1998,
/// eq. 4.3.5) is evaluated in the KZK run's medium. The old hard-coded
/// ρ₀ = 1000 kg/m³ and c₀ = 1540 m/s gave 1.13× this liver-like x̄.
#[test]
fn shock_distance_reads_the_kzk_medium() {
    let kzk = crate::forward::nonlinear::kzk::KZKConfig {
        c0: 1450.0,
        rho0: 1060.0,
        b_over_a: 6.75,
        frequency: 2.0 * MHZ_TO_HZ,
        ..crate::forward::nonlinear::kzk::KZKConfig::default()
    };
    let config = HarmonicConfig::for_kzk(&kzk);
    assert_eq!(config.frequency, kzk.frequency);
    assert_eq!(config.b_a, kzk.b_over_a);
    let tracker = HarmonicTracker::new(config);
    let p0 = MPA_TO_PA;
    let beta = 1.0 + 6.75 / 2.0;
    let expected = 1060.0 * 1450.0_f64.powi(3) / (beta * TWO_PI * 2.0 * MHZ_TO_HZ * p0);
    let got = tracker.predict_shock_distance(p0).expect("shock distance");
    assert!(
        (got - expected).abs() <= 1e-12 * expected,
        "{got} vs {expected}"
    );
}
