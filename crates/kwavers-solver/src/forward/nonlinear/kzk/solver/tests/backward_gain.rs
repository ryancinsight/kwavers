//! Backward-march absorption compensation (#1841).
//!
//! A forward march of length L followed by a backward march of length L must
//! return the source inside the compensation band (Treeby, Zhang & Cox 2010,
//! Inverse Problems 26, 115003, §3), must not amplify bins above the cutoff,
//! and must leave forward marches untouched.

use super::direction::{amplitude_at, plane_wave_config};
use crate::forward::nonlinear::kzk::{
    AbsorptionCompensation, BackwardAbsorption, BeyondBand, CompensationCutoff, KZKConfig,
    KZKSolver, PropagationDirection,
};
use kwavers_core::constants::numerical::{MHZ_TO_HZ, TWO_PI};
use kwavers_math::fft::Complex64;
use kwavers_medium::absorption::power_law::power_law_db_cm_to_np_m;
use leto::Array2;

const STEPS: usize = 100;
const LOW: f64 = MHZ_TO_HZ;
const HIGH: f64 = 3.0 * MHZ_TO_HZ;

/// Two-tone source `sin(2π·1MHz·τ) + sin(2π·3MHz·τ)` on every transverse point.
fn set_two_tone(solver: &mut KZKSolver, config: &KZKConfig) {
    for t in 0..config.nt {
        let tau = t as f64 * config.dt;
        let value = (TWO_PI * LOW * tau).sin() + (TWO_PI * HIGH * tau).sin();
        for j in 0..config.ny {
            for i in 0..config.nx {
                solver.pressure[[i, j, t]] = Complex64::new(value, 0.0);
            }
        }
    }
    solver.pressure_prev.assign(&solver.pressure);
}

/// March `STEPS` forward (if `forward_first`) then `STEPS` backward and return
/// the (1 MHz, 3 MHz) amplitudes at (1, 1).
fn round_trip(policy: BackwardAbsorption, forward_first: bool) -> (f64, f64, KZKConfig) {
    let config = plane_wave_config(PropagationDirection::Forward, STEPS, policy);
    let mut solver = KZKSolver::new(config.clone()).expect("solver");
    set_two_tone(&mut solver, &config);
    if forward_first {
        solver.solve(STEPS).expect("forward march");
    }
    solver.config.propagation_direction = PropagationDirection::Backward;
    solver.solve(STEPS).expect("backward march");
    let signal = solver.get_time_signal(1, 1);
    (
        amplitude_at(&signal, LOW, config.dt),
        amplitude_at(&signal, HIGH, config.dt),
        config,
    )
}

/// Cutoff 2 MHz, taper 0.5: exact gain up to 1 MHz, none at 3 MHz.
fn band_limited(beyond_band: BeyondBand) -> BackwardAbsorption {
    BackwardAbsorption::Compensate(AbsorptionCompensation {
        cutoff: CompensationCutoff::FrequencyHz(2.0 * MHZ_TO_HZ),
        taper_ratio: 0.5,
        beyond_band,
    })
}

fn loss(config: &KZKConfig, frequency: f64) -> f64 {
    let alpha = power_law_db_cm_to_np_m(config.alpha0, config.alpha_power, frequency);
    (-alpha * STEPS as f64 * config.dz).exp()
}

/// Default policy: 5 cm of 0.5 dB/(cm·MHz^1.1) puts the 40 dB cutoff at
/// ≈12 MHz, above the 4 MHz Nyquist bin, so the whole spectrum is restored:
/// both tones come back at unit amplitude to 1e-10. Under `Attenuate` the
/// 1 MHz tone comes back at exp(−2α(f)L) ≈ 0.562 instead.
#[test]
fn forward_then_backward_recovers_the_source() {
    let (low, high, config) = round_trip(BackwardAbsorption::default(), true);
    assert!((low - 1.0).abs() < 1e-10, "1 MHz recovered as {low}");
    assert!((high - 1.0).abs() < 1e-10, "3 MHz recovered as {high}");

    let (low, _, _) = round_trip(BackwardAbsorption::Attenuate, true);
    let doubled = loss(&config, LOW).powi(2);
    assert!(
        (low - doubled).abs() < 1e-9,
        "Attenuate: {low} vs {doubled}"
    );
}

/// Band-limited gain: the in-band tone is restored exactly; the tone above
/// the cutoff keeps its forward loss (Unity), loses it twice (Attenuate) or
/// is removed (Zero), and is never amplified.
#[test]
fn bins_beyond_the_band_are_not_amplified() {
    let (low, high, config) = round_trip(band_limited(BeyondBand::Unity), true);
    assert!((low - 1.0).abs() < 1e-10, "1 MHz recovered as {low}");
    assert!((high - loss(&config, HIGH)).abs() < 1e-10, "3 MHz: {high}");

    let (low, high, _) = round_trip(band_limited(BeyondBand::Attenuate), true);
    assert!((low - 1.0).abs() < 1e-10, "1 MHz recovered as {low}");
    let twice = loss(&config, HIGH).powi(2);
    assert!((high - twice).abs() < 1e-10, "3 MHz: {high} vs {twice}");

    // Low-pass: in-band tone restored, the tone above the cutoff removed.
    let (low, high, _) = round_trip(band_limited(BeyondBand::Zero), true);
    assert!((low - 1.0).abs() < 1e-10, "1 MHz recovered as {low}");
    assert!(high < 1e-10, "3 MHz not removed: {high}");

    // Backward march alone: in-band gain exp(+αL), unit gain beyond.
    let (low, high, _) = round_trip(band_limited(BeyondBand::Unity), false);
    let gain = loss(&config, LOW).recip();
    assert!((low - gain).abs() < 1e-9, "1 MHz gain {low} vs {gain}");
    assert!((high - 1.0).abs() < 1e-10, "3 MHz amplified to {high}");
}

/// The backward policy never touches a forward march: a focused, nonlinear,
/// diffracting forward run is bit-for-bit identical under every policy.
#[test]
fn forward_march_is_independent_of_the_backward_policy() {
    let run = |backward_absorption| {
        let config = KZKConfig {
            nx: 16,
            ny: 16,
            nz: 32,
            nt: 64,
            dx: 1.0e-3,
            dz: 1.0e-3,
            dt: 1.0 / (16.0 * MHZ_TO_HZ),
            backward_absorption,
            ..Default::default()
        };
        let mut solver = KZKSolver::new(config.clone()).expect("solver");
        let mut source = Array2::zeros((config.nx, config.ny));
        for j in 0..config.ny {
            for i in 0..config.nx {
                let r2 = (i as f64 - 8.0).powi(2) + (j as f64 - 8.0).powi(2);
                source[[i, j]] = 1.0e5 * (-r2 / 16.0).exp();
            }
        }
        solver.set_focused_source(source, MHZ_TO_HZ, 0.05);
        solver.solve(8).expect("forward march");
        solver.pressure.iter().copied().collect::<Vec<_>>()
    };
    let attenuate = run(BackwardAbsorption::Attenuate);
    assert_eq!(attenuate, run(BackwardAbsorption::default()));
    assert_eq!(attenuate, run(band_limited(BeyondBand::Attenuate)));
    assert_eq!(attenuate, run(band_limited(BeyondBand::Zero)));
}

/// Absorption parameters that would void the backward gain cap (a negative
/// α₀ is a forward gain; NaN/∞ poison every mask) are rejected up front.
#[test]
fn invalid_absorption_parameters_are_rejected() {
    let valid = plane_wave_config(
        PropagationDirection::Backward,
        STEPS,
        BackwardAbsorption::default(),
    );
    assert!(crate::forward::nonlinear::kzk::validate_config(&valid).is_ok());
    for (alpha0, alpha_power) in [
        (-0.1, 1.1),
        (f64::NAN, 1.1),
        (0.5, f64::INFINITY),
        (0.5, f64::NAN),
    ] {
        let config = KZKConfig {
            alpha0,
            alpha_power,
            ..valid.clone()
        };
        assert!(
            crate::forward::nonlinear::kzk::validate_config(&config).is_err(),
            "alpha0 = {alpha0}, y = {alpha_power}"
        );
    }
}
