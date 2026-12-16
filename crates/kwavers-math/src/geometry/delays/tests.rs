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
