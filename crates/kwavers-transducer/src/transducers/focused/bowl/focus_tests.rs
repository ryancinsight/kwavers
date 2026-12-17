//! Focusing tests for the retarded bowl field and its firing delays (#1349).

use super::tests::{frequency, length, point, pressure, raw_point};
use super::*;
use aequitas::systems::si::units::{Hertz, Second, SquareMeter};
use kwavers_core::constants::numerical::{FOUR_PI, MHZ_TO_HZ, TWO_PI};

/// Harmonic amplitude |p| at `point` from two samples a quarter period apart.
fn peak_bowl_pressure(bowl: &BowlTransducer, point: [f64; 3]) -> f64 {
    let omega = TWO_PI * bowl.config.frequency.in_unit::<Hertz>();
    let quarter_period = TWO_PI / omega / 4.0;
    bowl.pressure_at(point, 0.0, omega)
        .hypot(bowl.pressure_at(point, quarter_period, omega))
}

/// The bowl field must focus: with the retarded time `|x − x_i|/c` every
/// element arrives in phase at the centre of curvature, so the focal peak is
/// the coherent sum `A Σ S_i D_i / (4π R)` and far exceeds the face. Before
/// #1349 every element was retarded by the same `|x_focus − x_i|/c`, the
/// field peaked at the bowl face and the focus reached 0.27× the face value.
#[test]
fn bowl_field_focuses_at_the_centre_of_curvature() {
    let radius = 0.064;
    let config = BowlConfig {
        radius_of_curvature: length(radius),
        diameter: length(0.064),
        center: point([0.0, 0.0, 0.0]),
        focus: point([0.0, 0.0, radius]),
        frequency: frequency(MHZ_TO_HZ),
        amplitude: pressure(1.0),
        apply_directivity: false,
        ..Default::default()
    };
    let bowl = BowlTransducer::with_element_count(config, 2000).unwrap();
    for delay in bowl.firing_delays() {
        assert!(delay.in_unit::<Second>().abs() < 1e-15);
    }
    let coherent: f64 = bowl
        .element_areas()
        .iter()
        .map(|area| area.in_unit::<SquareMeter>() / (FOUR_PI * radius))
        .sum();

    let at_focus = peak_bowl_pressure(&bowl, [0.0, 0.0, radius]);
    let near_face = peak_bowl_pressure(&bowl, [0.0, 0.0, 2.0e-3]);
    assert!(
        (at_focus - coherent).abs() < 1e-3 * coherent,
        "focal peak {at_focus} vs coherent sum {coherent}"
    );
    assert!(
        at_focus > 10.0 * near_face,
        "focus {at_focus} vs face {near_face}"
    );
}

/// For a focus off the centre of curvature the farthest element must fire
/// first, so that firing delay plus flight time is the same for every element.
#[test]
fn off_centre_focus_fires_the_farthest_element_first() {
    let mut bowl = BowlTransducer::with_element_count(
        BowlConfig {
            apply_directivity: false,
            ..Default::default()
        },
        64,
    )
    .unwrap();
    let focus = [0.004, 0.0, 0.05];
    bowl.set_focus(point(focus)).unwrap();
    let arrivals: Vec<f64> = bowl
        .element_positions()
        .iter()
        .zip(bowl.firing_delays())
        .map(|(&position, delay)| {
            let p = raw_point(position);
            let d =
                ((p[0] - focus[0]).powi(2) + (p[1] - focus[1]).powi(2) + (p[2] - focus[2]).powi(2))
                    .sqrt();
            delay.in_unit::<Second>() + d / SOUND_SPEED_WATER
        })
        .collect();
    for arrival in &arrivals {
        assert!((arrival - arrivals[0]).abs() < 1e-15);
    }
}
