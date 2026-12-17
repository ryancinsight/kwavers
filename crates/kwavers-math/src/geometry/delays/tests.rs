//! Tests for array delay laws.
use super::*;
use crate::geometry::distance3;
use eunomia::assert_relative_eq;
use kwavers_core::constants::fundamental::SOUND_SPEED_TISSUE;
use kwavers_core::constants::numerical::MHZ_TO_HZ;

#[test]
fn focus_phase_delays_are_non_negative_and_symmetric() {
    let positions = vec![
        [-0.75e-3, 0.0, 0.0],
        [-0.25e-3, 0.0, 0.0],
        [0.25e-3, 0.0, 0.0],
        [0.75e-3, 0.0, 0.0],
    ];

    let delays =
        focus_phase_delays(&positions, [0.0, 0.0, 0.05], MHZ_TO_HZ, SOUND_SPEED_TISSUE).unwrap();

    for &delay in delays.iter() {
        assert!(delay >= 0.0);
    }

    assert_relative_eq!(delays[0], delays[3], epsilon = 1e-10);
    assert_relative_eq!(delays[1], delays[2], epsilon = 1e-10);
}

#[test]
fn plane_wave_broadside_has_zero_phase_delays_for_x_array() {
    let positions = vec![[0.0, 0.0, 0.0], [0.001, 0.0, 0.0], [0.002, 0.0, 0.0]];
    let delays =
        plane_wave_phase_delays(&positions, [0.0, 0.0, 1.0], MHZ_TO_HZ, SOUND_SPEED_TISSUE)
            .unwrap();
    for &delay in delays.iter() {
        assert_relative_eq!(delay, 0.0, epsilon = 1e-10);
    }
}

#[test]
fn focus_firing_delays_equalise_arrival_at_focus() {
    // Szabo (2014) §7.3: τ_i + d_i/c is the same for every element.
    let positions: Vec<[f64; 3]> = (0..9)
        .map(|i| [(i as f64 - 4.0) * 1e-3, 0.0, 0.0])
        .collect();
    let focus = [1.5e-3, 0.0, 0.03];
    let delays = focus_firing_delays(&positions, focus, SOUND_SPEED_TISSUE).unwrap();
    let arrival = |i: usize| delays[i] + distance3(positions[i], focus) / SOUND_SPEED_TISSUE;
    for i in 0..positions.len() {
        assert_relative_eq!(arrival(i), arrival(0), epsilon = 1e-15);
        assert!(delays[i] >= 0.0);
    }
    // The element farthest from the focus fires first.
    assert_relative_eq!(delays[0], 0.0, epsilon = 1e-18);
    let phases = focus_phase_delays(&positions, focus, MHZ_TO_HZ, SOUND_SPEED_TISSUE).unwrap();
    for i in 0..positions.len() {
        assert_relative_eq!(phases[i], TWO_PI * MHZ_TO_HZ * delays[i], epsilon = 1e-12);
    }
}

#[test]
fn plane_wave_firing_delays_follow_the_wavefront_and_oppose_steering_phases() {
    let theta = 0.2_f64;
    let direction = [theta.sin(), 0.0, theta.cos()];
    let positions: Vec<[f64; 3]> = (0..5)
        .map(|i| [(i as f64 - 2.0) * 1e-3, 0.0, 0.0])
        .collect();
    let delays = plane_wave_firing_delays(&positions, direction, SOUND_SPEED_TISSUE).unwrap();
    let phases =
        plane_wave_phase_delays(&positions, direction, MHZ_TO_HZ, SOUND_SPEED_TISSUE).unwrap();
    let omega = TWO_PI * MHZ_TO_HZ;
    for i in 0..positions.len() {
        // An element farther along n̂ fires later by x_i sin θ / c (min = 0).
        let expected = (positions[i][0] - positions[0][0]) * theta.sin() / SOUND_SPEED_TISSUE;
        assert_relative_eq!(delays[i], expected, epsilon = 1e-18);
        // Steering phases are −ω × arrival time: opposite sign, same slope.
        assert_relative_eq!(
            delays[i] - delays[0],
            -(phases[i] - phases[0]) / omega,
            epsilon = 1e-18
        );
    }
    let steered =
        spherical_steering_firing_delays(&positions, theta, 0.0, SOUND_SPEED_TISSUE).unwrap();
    for i in 0..positions.len() {
        assert_relative_eq!(steered[i], delays[i], epsilon = 1e-18);
    }
}

#[test]
fn plane_wave_compounding_delay_matches_montaldo_round_trip() {
    // Montaldo et al. (2009) §II: τ = (x sinθ + z cosθ + √((x − x_e)² + z²))/c.
    // Pixel (0, 20 mm), θ = 10°, elements at 0 and 9.6 mm, c = 1540 m/s.
    let theta = 10.0_f64.to_radians();
    let c = 1540.0;
    let centre = plane_wave_compounding_delay(0.0, 0.02, 0.0, theta, c);
    let edge = plane_wave_compounding_delay(0.0, 0.02, 9.6e-3, theta, c);
    assert_relative_eq!(centre, 25.78e-6, epsilon = 0.01e-6);
    assert_relative_eq!(edge, 27.20e-6, epsilon = 0.01e-6);
    // Broadside, element under the pixel: the round trip is 2z/c.
    assert_relative_eq!(
        plane_wave_compounding_delay(3e-3, 0.02, 3e-3, 0.0, c),
        0.04 / c,
        epsilon = 1e-18
    );
}

/// The laws are generic over the point type: `(f64, f64, f64)` tuples give
/// exactly the delays of the equivalent `[f64; 3]` arrays.
#[test]
fn tuple_and_array_positions_give_identical_delays() {
    let arrays: Vec<[f64; 3]> = (0..6)
        .map(|i| [(f64::from(i) - 2.5) * 0.4e-3, 0.1e-3, 0.0])
        .collect();
    let tuples: Vec<(f64, f64, f64)> = arrays.iter().map(|&[x, y, z]| (x, y, z)).collect();
    let focus = [2.0e-3, 0.0, 0.03];
    let direction = spherical_direction(0.2, 0.1).unwrap();

    assert_eq!(
        focus_firing_delays(&tuples, focus, SOUND_SPEED_TISSUE).unwrap(),
        focus_firing_delays(&arrays, focus, SOUND_SPEED_TISSUE).unwrap()
    );
    assert_eq!(
        plane_wave_firing_delays(&tuples, direction, SOUND_SPEED_TISSUE).unwrap(),
        plane_wave_firing_delays(&arrays, direction, SOUND_SPEED_TISSUE).unwrap()
    );
}

/// `φ_i = ω τ_i`: converting the focusing firing delays reproduces
/// `focus_phase_delays` (Szabo 2014, §7.3).
#[test]
fn firing_to_phase_delays_scales_by_angular_frequency() {
    let positions = [[-1.0e-3, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0e-3, 0.0, 0.0]];
    let focus = [0.0, 0.0, 0.02];
    let firing = focus_firing_delays(&positions, focus, SOUND_SPEED_TISSUE).unwrap();
    let phases = firing_to_phase_delays(firing.clone(), MHZ_TO_HZ).unwrap();
    for (phase, tau) in phases.iter().zip(firing.iter()) {
        assert_relative_eq!(*phase, TWO_PI * MHZ_TO_HZ * tau, epsilon = 1e-12);
    }
    assert_eq!(
        phases,
        focus_phase_delays(&positions, focus, MHZ_TO_HZ, SOUND_SPEED_TISSUE).unwrap()
    );
    assert!(firing_to_phase_delays(firing, 0.0).is_err());
}
