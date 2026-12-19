use super::tests::{argmax_voxel, make_config, synthesize_point_reflector_rf};
use super::{delay_and_sum_cpu, Array4, Beamforming3dApodizationWindow};
use aequitas::systems::si::quantities::Frequency as SiFrequency;
use aequitas::systems::si::units::Megahertz;

/// ## Acceptance: steered plane wave images at the true position
///
/// A point reflector at (6 mm, 0, +12 mm) insonified by a plane wave
/// steered θ = 20° in the x–z plane must reconstruct at voxel
/// (21, 15, 37). The transmit delay `(z·cos θ + x·sin θ)/c` is computed
/// independently in the synthesis helper from θ itself. Without the
/// transmit leg the peak is displaced axially by the missing
/// `τ_tx ≈ 8.9 µs` (≈ 13 mm of range) and mirrored laterally.
#[test]
fn das_point_reflector_images_at_true_position_steered() {
    let theta = 20.0_f64.to_radians();
    let mut config = make_config(
        (5, 5, 1),
        (1e-3, 1e-3, 1e-3),
        (31, 31, 51),
        1500.0,
        SiFrequency::from_unit::<Megahertz>(10.0).into_base(),
    );
    config.transmit_steering_angles = vec![(theta, 0.0)];
    // Reflector at (6 mm, 0, +12 mm); direction (sin θ, 0, cos θ).
    let rf = synthesize_point_reflector_rf(
        &config,
        [6e-3, 0.0, 12e-3],
        [theta.sin(), 0.0, theta.cos()],
        256,
    );
    let vol =
        delay_and_sum_cpu(&rf, &config, &Beamforming3dApodizationWindow::Rectangular).unwrap();
    let peak = argmax_voxel(&vol);
    assert!(
        peak.0.abs_diff(21) <= 1 && peak.1.abs_diff(15) <= 1 && peak.2.abs_diff(37) <= 1,
        "steered reflector must image at voxel (21, 15, 37) ± 1, got {peak:?}"
    );
}

#[test]
fn compound_distinct_transmit_frames_at_the_same_reflector() {
    let theta = 20.0_f64.to_radians();
    let phi = -25.0_f64.to_radians();
    let mut config = make_config(
        (5, 5, 1),
        (1e-3, 1e-3, 1e-3),
        (31, 31, 51),
        1500.0,
        SiFrequency::from_unit::<Megahertz>(10.0).into_base(),
    );
    let reflector = [6e-3, -4e-3, 12e-3];
    config.transmit_steering_angles = vec![(0.0, 0.0), (theta, 0.0), (0.0, phi)];
    let directions = [
        [0.0, 0.0, 1.0],
        [theta.sin(), 0.0, theta.cos()],
        [0.0, phi.sin(), phi.cos()],
    ];
    let mut rf = Array4::<f32>::zeros((3, 25, 256, 1));
    for (frame, direction) in directions.into_iter().enumerate() {
        let single = synthesize_point_reflector_rf(&config, reflector, direction, 256);
        for ch in 0..25 {
            for sample in 0..256 {
                rf[[frame, ch, sample, 0]] = single[[0, ch, sample, 0]];
            }
        }
    }
    let window = Beamforming3dApodizationWindow::Rectangular;
    let volume = delay_and_sum_cpu(&rf, &config, &window).unwrap();
    let peak = argmax_voxel(&volume);
    assert!(
        peak.0.abs_diff(21) <= 1 && peak.1.abs_diff(11) <= 1 && peak.2.abs_diff(37) <= 1,
        "compounded reflector peak: {peak:?}"
    );
    // With all 25 channels aligned in all three frames, interpolation
    // of the unit Gaussian pulses must preserve most of the coherent gain.
    assert!(volume[[21, 11, 37]] > 18.0);
    config.transmit_steering_angles.pop();
    assert!(delay_and_sum_cpu(&rf, &config, &window).is_err());
    config.transmit_steering_angles = vec![(f64::NAN, 0.0)];
    assert!(delay_and_sum_cpu(&rf, &config, &window).is_err());
}
