//! Unit tests for [`super::AutocorrelationEstimator`] and its configuration.

use super::*;
use eunomia::assert_relative_eq;
use leto::Array3;
use std::f64::consts::PI;

#[test]
fn test_autocorrelation_config() {
    let config = AutocorrelationConfig::default();

    // Check Nyquist velocity is reasonable
    let v_nyquist = config.nyquist_velocity().unwrap().into_base();
    assert!(v_nyquist > 0.0, "Nyquist velocity should be positive");

    // Velocity resolution = full Nyquist span / ensemble bins = 2·v_nyq/N,
    // equivalently c·PRF/(2·f₀·N·cosθ). Value-semantic check against the
    // closed form (catches the inverted-PRF formula that gave ~5e-9 m/s).
    let v_res = config.velocity_resolution().unwrap().into_base();
    let expected = config.sound_speed.into_base() * config.prf.into_base()
        / (2.0
            * config.center_frequency.into_base()
            * config.ensemble_size as f64
            * config.beam_angle.into_base().cos());
    assert_relative_eq!(v_res, expected, max_relative = 1e-12);
    assert_relative_eq!(
        v_res,
        2.0 * v_nyquist / config.ensemble_size as f64,
        max_relative = 1e-12
    );
    // A real-world sanity band: tens of mm/s, well below Nyquist.
    assert!(
        (0.01..0.2).contains(&v_res),
        "velocity resolution {v_res} m/s outside the physically plausible band"
    );
    assert!(
        v_res < v_nyquist,
        "resolution must be finer than Nyquist span"
    );
}

#[test]
fn test_phase_to_velocity_conversion() {
    let config = AutocorrelationConfig {
        center_frequency: Frequency::from_unit::<aequitas::systems::si::units::Megahertz>(5.0),
        prf: Frequency::from_base(4e3),
        sound_speed: Velocity::from_base(SOUND_SPEED_TISSUE),
        beam_angle: Angle::from_base(0.0), // cos(0) = 1
        ..Default::default()
    };

    let estimator = AutocorrelationEstimator::new(config);

    // Test zero phase → zero velocity
    let v = estimator
        .config
        .scale()
        .unwrap()
        .phase_velocity(0.0)
        .into_base();
    assert_relative_eq!(v, 0.0, epsilon = 1e-9);

    // Test π/2 phase (should give specific velocity)
    let v_pi2 = estimator
        .config
        .scale()
        .unwrap()
        .phase_velocity(PI / 2.0)
        .into_base();
    assert!(v_pi2 > 0.0, "Positive phase should give positive velocity");

    // Test -π/2 phase (should give negative velocity)
    let v_neg = estimator
        .config
        .scale()
        .unwrap()
        .phase_velocity(-PI / 2.0)
        .into_base();
    assert!(v_neg < 0.0, "Negative phase should give negative velocity");
    assert_relative_eq!(v_neg, -v_pi2, epsilon = 1e-9);
}

#[test]
fn test_estimate_zero_signal() {
    let config = AutocorrelationConfig::default();
    let estimator = AutocorrelationEstimator::new(config);

    // Create zero I/Q data
    let iq_data = Array3::<Complex64>::zeros((10, 16, 8));

    let estimate = estimator
        .estimate_with_power(&iq_data.view())
        .expect("zero signal satisfies the estimator shape contract");

    // Zero signal should give zero velocity
    assert!(
        estimate.velocity.iter().all(|&v| v == 0.0),
        "Zero signal should give zero velocity"
    );

    // Zero signal should give high variance (no correlation)
    assert!(
        estimate.variance.iter().all(|&var| var > 0.5),
        "Zero signal should give high variance"
    );
    assert!(
        estimate.power.iter().all(|&power| power == 0.0),
        "zero I/Q must have zero lag-zero power"
    );
}

#[test]
fn estimate_with_power_preserves_coherent_iq_contract() {
    const ENSEMBLE_SIZE: usize = 8;
    let phase_step = PI / 3.0;
    let config = AutocorrelationConfig {
        center_frequency: Frequency::from_unit::<aequitas::systems::si::units::Megahertz>(5.0),
        prf: Frequency::from_base(4e3),
        sound_speed: Velocity::from_base(SOUND_SPEED_TISSUE),
        beam_angle: Angle::from_base(0.0),
        ensemble_size: ENSEMBLE_SIZE,
        ..Default::default()
    };
    let iq_data = Array3::from_shape_fn((ENSEMBLE_SIZE, 2, 3), |[pulse, _, _]| {
        let phase = phase_step * pulse as f64;
        Complex64::new(phase.cos(), phase.sin())
    });

    let estimate = AutocorrelationEstimator::new(config.clone())
        .estimate_with_power(&iq_data.view())
        .expect("coherent I/Q satisfies the estimator contract");
    let expected_velocity = phase_step * config.sound_speed.into_base() * config.prf.into_base()
        / (FOUR_PI * config.center_frequency.into_base());
    // Each cell performs seven complex products/additions plus
    // normalization; γ_128 = 128ε / (1 - 128ε) conservatively includes
    // the phase conversion and scalar rescaling roundoff.
    let roundoff = 128.0 * f64::EPSILON;
    let epsilon = roundoff / (1.0 - roundoff);

    for ([depth, beam], velocity) in estimate.velocity.indexed_iter() {
        assert_relative_eq!(*velocity, expected_velocity, epsilon = epsilon);
        assert_relative_eq!(estimate.variance[[depth, beam]], 0.0, epsilon = epsilon);
        assert_relative_eq!(estimate.power[[depth, beam]], 1.0, epsilon = epsilon);
    }
}

#[test]
fn test_variance_filtering() {
    let config = AutocorrelationConfig {
        variance_threshold: Dimensionless::from_base(0.3),
        ..Default::default()
    };
    let estimator = AutocorrelationEstimator::new(config);

    let velocity = Array2::from_shape_fn((4, 4), |[i, j]| (i + j) as f64);
    let variance = Array2::from_shape_fn((4, 4), |[i, j]| {
        if i + j < 4 {
            0.2
        } else {
            0.5
        } // High variance in bottom-right
    });

    let filtered = estimator.filter_by_variance(&velocity, &variance);

    // Low-variance estimates should be preserved
    assert_eq!(filtered[[0, 0]], velocity[[0, 0]]);
    assert_eq!(filtered[[1, 1]], velocity[[1, 1]]);

    // High-variance estimates should be zeroed
    assert_eq!(filtered[[3, 3]], 0.0);
    assert_eq!(filtered[[2, 3]], 0.0);
}
