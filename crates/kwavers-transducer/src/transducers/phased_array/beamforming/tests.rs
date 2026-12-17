use super::*;
use kwavers_core::constants::fundamental::SOUND_SPEED_TISSUE;
use kwavers_core::constants::numerical::MHZ_TO_HZ;

#[test]
fn test_focus_delays_symmetry() {
    let calculator = BeamformingCalculator::with_medium(SOUND_SPEED_TISSUE, MHZ_TO_HZ);

    // Symmetric linear array
    let positions = vec![
        (-1.5e-3, 0.0, 0.0),
        (-0.5e-3, 0.0, 0.0),
        (0.5e-3, 0.0, 0.0),
        (1.5e-3, 0.0, 0.0),
    ];

    let target = (0.0, 0.0, 0.05); // Axial focus

    let delays = calculator
        .calculate_focus_delays(&positions, target)
        .unwrap();

    assert_eq!(delays.len(), 4);

    // Symmetric array should have symmetric delays
    assert!((delays[0] - delays[3]).abs() < 1e-10);
    assert!((delays[1] - delays[2]).abs() < 1e-10);

    // All delays should be non-negative (normalized)
    for &delay in &delays {
        assert!(delay >= 0.0);
    }
}

#[test]
fn test_steering_delays_broadside() {
    let calculator = BeamformingCalculator::with_medium(SOUND_SPEED_TISSUE, MHZ_TO_HZ);

    let positions = vec![(0.0, 0.0, 0.0), (0.001, 0.0, 0.0), (0.002, 0.0, 0.0)];

    // Broadside: theta = 0 (axial)
    let delays = calculator
        .calculate_steering_delays(&positions, 0.0, 0.0)
        .unwrap();

    assert_eq!(delays.len(), 3);

    // All delays should be zero for broadside
    for &delay in &delays {
        assert!(delay.abs() < 1e-10);
    }
}

#[test]
fn test_plane_wave_delays() {
    let calculator = BeamformingCalculator::with_medium(SOUND_SPEED_TISSUE, MHZ_TO_HZ);

    let positions = vec![(0.0, 0.0, 0.0), (0.001, 0.0, 0.0)];

    // Axial plane wave
    let direction = (0.0, 0.0, 1.0);
    let delays = calculator
        .calculate_plane_wave_delays(&positions, direction)
        .unwrap();

    assert_eq!(delays.len(), 2);

    // Broadside should have zero delays
    for &delay in &delays {
        assert!(delay.abs() < 1e-10);
    }
}

#[test]
fn test_beam_width_positive() {
    let calculator = BeamformingCalculator::with_medium(SOUND_SPEED_TISSUE, MHZ_TO_HZ);

    let beam_width = calculator.calculate_beam_width(0.01); // 1cm aperture

    assert!(beam_width > 0.0);
    assert!(beam_width.is_finite());
}

#[test]
fn test_focal_zone_positive() {
    let calculator = BeamformingCalculator::with_medium(SOUND_SPEED_TISSUE, MHZ_TO_HZ);

    let focal_zone = calculator.calculate_focal_zone(0.01, 0.05); // 1cm aperture, 5cm focus

    assert!(focal_zone > 0.0);
    assert!(focal_zone.is_finite());
}

/// Steering toward n̂ and focusing at a distant point along n̂ are the same
/// transmit law in the far field (Szabo 2014, §7.3). Before #1347 the steering
/// phases had the opposite sign to the focusing phases, so a phase law applied
/// as a delay would steer to the mirror angle.
#[test]
fn steering_delays_match_far_focus_along_the_same_direction() {
    let calculator = BeamformingCalculator::with_medium(SOUND_SPEED_TISSUE, MHZ_TO_HZ);
    let positions: Vec<_> = (0..8)
        .map(|i| ((i as f64 - 3.5) * 0.4e-3, 0.0, 0.0))
        .collect();
    let theta = 0.3_f64;
    let range = 1.0e3;
    let target = (range * theta.sin(), 0.0, range * theta.cos());

    let steering = calculator
        .calculate_steering_delays(&positions, theta, 0.0)
        .unwrap();
    let plane_wave = calculator
        .calculate_plane_wave_delays(&positions, (theta.sin(), 0.0, theta.cos()))
        .unwrap();
    let far_focus = calculator
        .calculate_focus_delays(&positions, target)
        .unwrap();

    for i in 0..positions.len() {
        assert!(steering[i] >= 0.0);
        assert!((steering[i] - plane_wave[i]).abs() < 1e-12);
        assert!(
            (steering[i] - far_focus[i]).abs() < 1e-3,
            "element {i}: steering {} vs far focus {}",
            steering[i],
            far_focus[i]
        );
    }
    // The element farthest along +x (toward the steering side) fires last.
    assert!(steering[7] > steering[0]);
}

/// Invalid geometry is reported as an error instead of a panic.
#[test]
fn invalid_steering_inputs_return_errors() {
    let calculator = BeamformingCalculator::with_medium(SOUND_SPEED_TISSUE, MHZ_TO_HZ);
    let positions = vec![(0.0, 0.0, 0.0), (0.001, 0.0, 0.0)];
    assert!(calculator
        .calculate_plane_wave_delays(&positions, (1.0, 1.0, 0.0))
        .is_err());
    assert!(calculator
        .calculate_steering_delays(&positions, f64::NAN, 0.0)
        .is_err());
    assert!(calculator.calculate_steering_delays(&[], 0.1, 0.0).is_err());
    assert!(calculator
        .calculate_focus_delays(&positions, (0.0, 0.0, f64::INFINITY))
        .is_err());
}
