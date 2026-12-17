//! Tests for the phased-array transducer.
use super::*;
use kwavers_medium::{DomainMediumParameters, MediumBuilder};
use kwavers_signal::NullSignal;

#[test]
fn position_visitor_matches_owned_positions() {
    let grid = Grid::new(25, 25, 13, 0.02, 0.02, 0.02).unwrap();
    let medium = MediumBuilder::build(&DomainMediumParameters::default(), &grid)
        .expect("water medium builds");
    let source = PhasedArrayTransducer::create(
        PhasedArrayConfig::default(),
        Arc::new(NullSignal),
        medium.as_ref(),
        &grid,
    )
    .expect("default phased array builds");
    let mut visited = Vec::new();
    source.for_each_position(&mut |position| visited.push(position));
    assert_eq!(visited, source.positions());
    assert!(!visited.is_empty());
}

const FREQUENCY: f64 = 5.0e6;

/// 32-element λ/2 array on the x axis, no cross-talk, driven by a 5 MHz sine.
fn sine_array(mode: BeamformingMode) -> (PhasedArrayTransducer, Grid, f64) {
    let grid = Grid::new(8, 8, 8, 1e-3, 1e-3, 1e-3).unwrap();
    let medium = MediumBuilder::build(&DomainMediumParameters::default(), &grid)
        .expect("water medium builds");
    let c = kwavers_medium::sound_speed_at(medium.as_ref(), 0.0, 0.0, 0.0, &grid).into_base();
    let wavelength = c / FREQUENCY;
    let config = PhasedArrayConfig {
        num_elements: 32,
        element_spacing: wavelength / 2.0,
        element_width: 0.45 * wavelength,
        frequency: FREQUENCY,
        enable_crosstalk: false,
        ..PhasedArrayConfig::default()
    };
    let signal = Arc::new(kwavers_signal::SineWave::new(FREQUENCY, 1.0, 0.0));
    let mut array = PhasedArrayTransducer::create(config, signal, medium.as_ref(), &grid)
        .expect("phased array builds");
    array
        .set_beamforming(mode)
        .expect("beamforming law applies");
    (array, grid, c)
}

/// Peak |p| over one steady-state period at `point`.
fn peak_pressure(array: &PhasedArrayTransducer, grid: &Grid, point: (f64, f64, f64)) -> f64 {
    let t0 = 60e-6;
    (0..64)
        .map(|n| t0 + n as f64 / (64.0 * FREQUENCY))
        .map(|t| {
            array
                .get_source_term(t, point.0, point.1, point.2, grid)
                .abs()
        })
        .fold(0.0, f64::max)
}

/// With the focusing law applied as firing delays every element arrives in
/// phase at the focus, so the peak equals the coherent sum Σ D_i/(4π r_i)
/// (Jensen 1996). Before #1347 the phase law became a static cos(φ_i) gain
/// and the focal peak was about 0.30× this bound.
#[test]
fn focus_mode_adds_every_element_in_phase_at_the_focus() {
    let focus = (0.0, 0.0, 0.03);
    let (array, grid, c) = sine_array(BeamformingMode::Focus { target: focus });
    let coherent: f64 = array
        .elements
        .iter()
        .map(|element| {
            let r = PhasedArrayTransducer::distance_to_element(element, focus.0, focus.1, focus.2);
            let theta = (focus.0 - element.position.0).atan2(focus.2 - element.position.2);
            element.directivity(theta, FREQUENCY, c) / (FOUR_PI * r)
        })
        .sum();

    let at_focus = peak_pressure(&array, &grid, focus);
    assert!(
        at_focus > 0.99 * coherent && at_focus <= coherent * (1.0 + 1e-9),
        "focal peak {at_focus} vs coherent sum {coherent}"
    );
    for lateral in [-2.0e-3, 2.0e-3] {
        let off_focus = peak_pressure(&array, &grid, (lateral, 0.0, focus.2));
        assert!(
            off_focus < 0.5 * at_focus,
            "x = {lateral}: {off_focus} vs {at_focus}"
        );
    }
}

/// Steering toward +θ must put the beam at +θ, not at the mirror angle −θ.
#[test]
fn steer_mode_points_the_beam_at_the_requested_angle() {
    let theta = 20.0_f64.to_radians();
    let (array, grid, _) = sine_array(BeamformingMode::Steer { theta, phi: 0.0 });
    let range = 0.03;
    let toward = peak_pressure(
        &array,
        &grid,
        (range * theta.sin(), 0.0, range * theta.cos()),
    );
    let mirror = peak_pressure(
        &array,
        &grid,
        (-range * theta.sin(), 0.0, range * theta.cos()),
    );
    assert!(toward > 4.0 * mirror, "+θ {toward} vs −θ {mirror}");
}

/// `Custom` phases are firing time shifts `τ_i = φ_i/(2πf)` (Szabo 2014,
/// §7.3): supplying the focusing law's own phases reproduces the `Focus` field.
#[test]
fn custom_phases_are_applied_as_firing_delays() {
    let focus = (0.0, 0.0, 0.03);
    let (focused, grid, _) = sine_array(BeamformingMode::Focus { target: focus });
    let (custom, _, _) = sine_array(BeamformingMode::Custom {
        delays: focused.element_delays(),
    });
    for t in [20e-6, 40e-6, 61.3e-6] {
        for point in [focus, (2.0e-3, 0.0, 0.03)] {
            let expected = focused.get_source_term(t, point.0, point.1, point.2, &grid);
            let actual = custom.get_source_term(t, point.0, point.1, point.2, &grid);
            assert!(
                (actual - expected).abs() <= 1e-12 * expected.abs().max(1.0),
                "t = {t}, {point:?}: custom {actual} vs focus {expected}"
            );
        }
    }
}

/// A `Custom` law with the wrong element count is an error and leaves the
/// previous mode and delays untouched, instead of being silently truncated.
#[test]
fn custom_law_with_wrong_length_is_rejected_without_changing_state() {
    let (mut array, _, _) = sine_array(BeamformingMode::Focus {
        target: (0.0, 0.0, 0.03),
    });
    let before = array.element_delays();
    assert!(array
        .set_beamforming(BeamformingMode::Custom {
            delays: vec![0.0; 3]
        })
        .is_err());
    assert!(array
        .set_beamforming(BeamformingMode::PlaneWave {
            direction: (1.0, 1.0, 0.0)
        })
        .is_err());
    assert_eq!(array.element_delays(), before);
    assert!(array.focal_point().is_some());
}
