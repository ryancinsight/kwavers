//! Tests for array delay laws.
use super::*;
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
