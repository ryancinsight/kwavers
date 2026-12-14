//! Aperture constructors, directivity weighting and radial apodisation.

use super::*;

#[test]
fn disc_constructor_yields_the_audit_element_count() {
    // Steered-vortex audit: disc radius 12 mm, pitch 1.5 mm -> 197 elements.
    let array = PhasedArray::disc([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 12.0e-3, 1.5e-3);
    assert_eq!(array.element_count(), 197);
    // Centre element present, nothing outside the disc.
    assert!(array
        .positions()
        .iter()
        .any(|p| p[0] == 0.0 && p[1] == 0.0 && p[2] == 0.0));
    for p in array.positions() {
        let r = p[0].hypot(p[1]);
        assert!(r <= 12.0e-3 + 1e-12, "element at radius {r} outside disc");
        assert_eq!(p[2], 0.0);
    }
}

#[test]
fn grid_and_rings_constructors_count_elements() {
    let grid = PhasedArray::grid_aperture([0.0; 3], [0.0, 0.0, 1.0], 3, 2, 1.0e-3, 2.0e-3);
    assert_eq!(grid.element_count(), 6);
    // Centred: mean position is the centre.
    let mean = grid.positions().iter().fold([0.0; 3], |acc, p| {
        [
            acc[0] + p[0] / 6.0,
            acc[1] + p[1] / 6.0,
            acc[2] + p[2] / 6.0,
        ]
    });
    assert_close(mean[0], 0.0, 1e-15, "grid centre x");
    assert_close(mean[1], 0.0, 1e-15, "grid centre y");

    let rings = PhasedArray::rings(
        [0.0; 3],
        [0.0, 0.0, 1.0],
        &[RingSpec::new(0.0, 1), RingSpec::new(10.0e-3, 6)],
    );
    assert_eq!(rings.element_count(), 7);
}

#[test]
fn directivity_cosine_power_weights_by_angle_to_target() {
    // Element at (10, 0, 0) mm with normal +z; target (0, 0, 10) mm.
    // Direction to target is (-1, 0, 1)/sqrt(2), so cos(theta) = 1/sqrt(2)
    // and CosinePower(2) weighs 1/2. The phase law's focusing target is
    // the default radiation target.
    let array = PhasedArray::from_positions(
        [[10.0e-3, 0.0, 0.0], [0.0, 0.0, 0.0]],
        PhaseLaw::new().focusing([0.0, 0.0, 10.0e-3], K),
        DriveWaveform::new(1.0e6, 1.0),
    )
    .with_directivity(Directivity::CosinePower(2.0));
    assert_close(
        array.effective_amplitude(0),
        0.5,
        1e-12,
        "45-degree element",
    );
    assert_close(array.effective_amplitude(1), 1.0, 1e-12, "on-axis element");
}

#[test]
fn radial_apodisation_hann_peaks_at_centre_and_tapers_the_rim() {
    let array = PhasedArray::disc([0.0; 3], [0.0, 0.0, 1.0], 12.0e-3, 1.5e-3)
        .apply_radial_apodisation([0.0; 3], SignalWindowType::Hann);
    let mut centre_amp = 0.0;
    let mut rim_amp = 1.0;
    for (element, position) in array.elements().iter().zip(array.positions()) {
        let r = position[0].hypot(position[1]);
        if r == 0.0 {
            centre_amp = element.amplitude;
        }
        if (r - 12.0e-3).abs() < 1e-12 {
            rim_amp = element.amplitude;
        }
    }
    assert_close(centre_amp, 1.0, 1e-9, "Hann centre");
    assert!(rim_amp < 0.01, "Hann rim should taper to ~0, got {rim_amp}");
}
