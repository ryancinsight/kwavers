//! Regime selector — stated test cases (see `select_threshold` docs).

use super::*;

fn selector_blake_params() -> BlakeParams {
    BlakeParams {
        surface_tension: ART_SIGMA,
        initial_radius: 1.0e-6,
        ambient_pressure: ART_P0,
        vapor_pressure: 0.0,
    }
}

/// Inside the article's regime the selector picks the incubation-time
/// criterion; outside it, Blake.
#[test]
fn selector_picks_article_criterion_inside_regime() {
    let blake = selector_blake_params();
    let pulse_params = IncubationTimeParams::petrov_2026_water_pulse();
    let us_params = IncubationTimeParams::petrov_2026_water_ultrasonic();

    // Pulse identification regime (Besov range, all T < τ_min).
    for t in [2.9e-6, 6.0e-6] {
        let sel = select_threshold(&Excitation::Pulse { duration_s: t }, blake, pulse_params);
        assert!(
            matches!(sel, SelectedThreshold::IncubationTimePulse { .. }),
            "pulse T={t} must select the incubation-time criterion"
        );
    }
    // Harmonic loading across the article's Fig. 2 band, including
    // 25 kHz, where the article's own curve 1 is the ITC value.
    for f in [1.0e3, 25.0e3, 1.0e6] {
        let sel = select_threshold(&Excitation::Harmonic { frequency_hz: f }, blake, us_params);
        assert!(
            matches!(sel, SelectedThreshold::IncubationTimeUltrasonic { .. }),
            "harmonic f={f} must select the incubation-time criterion"
        );
    }
    // Outside the regime: quasi-static, long pulses, sub-band harmonic.
    assert!(matches!(
        select_threshold(&Excitation::QuasiStatic, blake, pulse_params),
        SelectedThreshold::Blake(_)
    ));
    assert!(matches!(
        select_threshold(
            &Excitation::Pulse { duration_s: 1.0e-3 },
            blake,
            pulse_params
        ),
        SelectedThreshold::Blake(_)
    ));
    assert!(matches!(
        select_threshold(
            &Excitation::Harmonic {
                frequency_hz: 100.0
            },
            blake,
            us_params
        ),
        SelectedThreshold::Blake(_)
    ));
}

/// Boundary ownership: T = τ_max is owned by the incubation-time side;
/// just above it, Blake. The 1 kHz harmonic band edge is likewise owned
/// by the incubation-time side.
#[test]
fn selector_boundary_ownership() {
    let blake = selector_blake_params();
    let pulse_params = IncubationTimeParams::petrov_2026_water_pulse();
    let us_params = IncubationTimeParams::petrov_2026_water_ultrasonic();
    assert!(matches!(
        select_threshold(
            &Excitation::Pulse {
                duration_s: pulse_params.tau_max
            },
            blake,
            pulse_params
        ),
        SelectedThreshold::IncubationTimePulse { .. }
    ));
    assert!(matches!(
        select_threshold(
            &Excitation::Pulse {
                duration_s: pulse_params.tau_max * 1.001
            },
            blake,
            pulse_params
        ),
        SelectedThreshold::Blake(_)
    ));
    assert!(matches!(
        select_threshold(
            &Excitation::Harmonic {
                frequency_hz: PETROV_2026_MIN_FREQUENCY_HZ
            },
            blake,
            us_params
        ),
        SelectedThreshold::IncubationTimeUltrasonic { .. }
    ));
}

/// Boundary discontinuity (a finding, pinned — not smoothed): at the
/// harmonic band edge the selected ITC value is P_s = 15.0 kPa while
/// Blake at the resonant radius is ≈ 101.3 kPa (≈ 6.8× jump, from the
/// article's two different P_s identifications); at the pulse boundary
/// T = τ_max the ITC value is exactly 225.0 kPa while Blake for a 1 µm
/// nucleus is ≈ 144 kPa.
#[test]
fn selector_boundary_discontinuity_is_as_documented() {
    let blake = selector_blake_params();
    let us_params = IncubationTimeParams::petrov_2026_water_ultrasonic();
    let sel = select_threshold(
        &Excitation::Harmonic {
            frequency_hz: 1.0e3,
        },
        blake,
        us_params,
    );
    let itc = sel.threshold_amplitude();
    let r = resonant_radius_for_frequency(1.0e3, ART_P0, ART_SIGMA, ART_RHO, ART_KAPPA);
    let blake_at_resonance = blake_threshold(ART_SIGMA, r, ART_P0, 0.0);
    assert!(
        (itc - 15.0e3).abs() / 15.0e3 < 0.02,
        "ITC at 1 kHz: {itc:.0}"
    );
    assert!(
        blake_at_resonance / itc > 6.0,
        "documented ≈6.8× jump: Blake {blake_at_resonance:.0} vs ITC {itc:.0}"
    );

    let pulse_params = IncubationTimeParams::petrov_2026_water_pulse();
    let sel = select_threshold(
        &Excitation::Pulse {
            duration_s: pulse_params.tau_max,
        },
        blake,
        pulse_params,
    );
    let itc = sel.threshold_amplitude();
    assert!(
        (itc - 225.0e3).abs() / 225.0e3 < 0.001,
        "ITC at T=τ_max: {itc:.0}, expected 225.0 kPa"
    );
    let blake_1um = blake.threshold_amplitude();
    assert!(
        itc / blake_1um > 1.4 && itc / blake_1um < 1.7,
        "documented pulse-boundary jump: ITC {itc:.0} vs Blake(1 µm) {blake_1um:.0}"
    );
}
