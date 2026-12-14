//! Phase-law sign and azimuth conventions against hand-computed values.

use super::*;

#[test]
fn focusing_phases_match_hand_computed_values() {
    // Element at the origin and one at (3, 4, 0) mm; target (0, 0, 30) mm.
    // R0 = 30 mm exactly; R1 = sqrt(3^2 + 4^2 + 30^2) mm = sqrt(925) mm.
    let positions = [[0.0, 0.0, 0.0], [3.0e-3, 4.0e-3, 0.0]];
    let target = [0.0, 0.0, 30.0e-3];
    let array = PhasedArray::from_positions(
        positions,
        PhaseLaw::new().focusing(target, K),
        DriveWaveform::new(1.0e6, 1.0),
    );
    let phases = array.phases();
    assert_close(phases[0], K * 30.0e-3, 1e-9, "on-axis element phase");
    assert_close(
        phases[1],
        K * (925.0e-6_f64).sqrt(),
        1e-9,
        "off-axis element phase",
    );

    // Referenced form: phi = k * (R - F) with F = 30 mm.
    let referenced = PhasedArray::from_positions(
        positions,
        PhaseLaw::new().focusing_referenced(target, K, 30.0e-3),
        DriveWaveform::new(1.0e6, 1.0),
    );
    let phases = referenced.phases();
    assert_close(phases[0], 0.0, 1e-12, "referenced on-axis phase");
    assert_close(
        phases[1],
        K * ((925.0e-6_f64).sqrt() - 30.0e-3),
        1e-9,
        "referenced off-axis phase",
    );
}

#[test]
fn focusing_law_coheres_at_the_target() {
    // The coherence condition the sign convention exists for: with
    // phi_e = +k * R_e, the retarded phase phi_e - k * R_e at the target
    // is the same (zero) for every element. A flipped sign leaves
    // -2 * k * R_e, which varies per element and fails here.
    let array = PhasedArray::disc([0.0; 3], [0.0, 0.0, 1.0], 6.0e-3, 1.5e-3);
    let target = [2.0e-3, -1.0e-3, 25.0e-3];
    let array = array.with_phase_law(PhaseLaw::new().focusing(target, K));
    for (phase, position) in array.phases().iter().zip(array.positions()) {
        let r = ((position[0] - target[0]).powi(2)
            + (position[1] - target[1]).powi(2)
            + (position[2] - target[2]).powi(2))
        .sqrt();
        assert_close(phase - K * r, 0.0, 1e-9, "retarded phase at target");
    }
}

#[test]
fn helical_term_winds_with_the_right_handedness() {
    // Eight elements on a 45-degree ring about the centre, charge m = 2.
    // Adjacent phase step must be +m * pi/4 = +pi/2 (not -pi/2), and the
    // element at theta = +90 degrees carries phase +m * pi/2 = +pi.
    let mut positions = Vec::new();
    for j in 0..8 {
        let theta = j as f64 * PI / 4.0;
        positions.push([10.0e-3 * theta.cos(), 10.0e-3 * theta.sin(), 0.0]);
    }
    positions.push([0.0, 0.0, 0.0]); // centre element: azimuth undefined -> 0
    let array = PhasedArray::from_positions(
        positions,
        PhaseLaw::new().helical(2, [0.0; 3], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
        DriveWaveform::new(1.0e6, 1.0),
    );
    let phases = array.phases();
    assert_close(phases[0], 0.0, 1e-12, "theta = 0");
    assert_close(phases[1], PI / 2.0, 1e-12, "theta = 45 deg, m = 2");
    assert_close(phases[2], PI, 1e-12, "theta = 90 deg, m = 2");
    assert_close(phases[4], 2.0 * PI, 1e-12, "theta = 180 deg, m = 2");
    assert_close(phases[8], 0.0, 1e-12, "centre element");
    // Total winding over the ring is exactly m * 2 pi (unwrapped sum of
    // adjacent differences, closing the loop).
    let mut winding = 0.0;
    for j in 0..8 {
        let mut d = phases[(j + 1) % 8] - phases[j];
        while d > PI {
            d -= TAU;
        }
        while d <= -PI {
            d += TAU;
        }
        winding += d;
    }
    assert_close(winding, 2.0 * TAU, 1e-9, "total winding for m = 2");
}

#[test]
fn helical_azimuth_is_about_the_array_centre_not_the_origin() {
    // The audit's array sits at absolute centre (21, 21, 3) mm on its
    // grid. An element 10 mm along +x from the centre has theta = 0; one
    // 10 mm along +y has theta = +pi/2. Measuring azimuth about the grid
    // origin instead would give entirely different phases.
    let centre = [21.0e-3, 21.0e-3, 3.0e-3];
    let array = PhasedArray::from_positions(
        [
            [31.0e-3, 21.0e-3, 3.0e-3],
            [21.0e-3, 31.0e-3, 3.0e-3],
            centre,
        ],
        PhaseLaw::new().helical(1, centre, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
        DriveWaveform::new(1.0e6, 1.0),
    );
    let phases = array.phases();
    assert_close(phases[0], 0.0, 1e-12, "+x element");
    assert_close(phases[1], PI / 2.0, 1e-12, "+y element");
    assert_close(phases[2], 0.0, 1e-12, "centre element");
}

#[test]
fn steering_shifts_the_phase_gradient_toward_the_target() {
    // Two elements at x = +/-12 mm, z = 0. Steering the target to
    // (+4, 0, 30) mm must make the +x element's phase SMALLER than the
    // -x element's by exactly k * (R+ - R-), R+ = sqrt(8^2 + 30^2) mm,
    // R- = sqrt(16^2 + 30^2) mm. The wrong sign steers the beam to -x.
    let positions = [[12.0e-3, 0.0, 0.0], [-12.0e-3, 0.0, 0.0]];
    let steered = PhasedArray::from_positions(
        positions,
        PhaseLaw::new().focusing([4.0e-3, 0.0, 30.0e-3], K),
        DriveWaveform::new(1.0e6, 1.0),
    );
    let phases = steered.phases();
    let expected = K * ((964.0e-6_f64).sqrt() - (1156.0e-6_f64).sqrt());
    assert!(expected < 0.0);
    assert_close(
        phases[0] - phases[1],
        expected,
        1e-9,
        "steering phase difference",
    );

    // On-axis target: the difference vanishes by symmetry.
    let on_axis = PhasedArray::from_positions(
        positions,
        PhaseLaw::new().focusing([0.0, 0.0, 30.0e-3], K),
        DriveWaveform::new(1.0e6, 1.0),
    );
    assert_close(
        on_axis.phases()[0] - on_axis.phases()[1],
        0.0,
        1e-12,
        "on-axis symmetry",
    );
}

#[test]
fn linear_term_is_the_exact_gradient_dot_product() {
    let law = PhaseLaw::new().linear([100.0, -50.0, 25.0]);
    assert_close(
        law.phase([0.01, 0.02, -0.04]),
        100.0 * 0.01 - 50.0 * 0.02 + 25.0 * -0.04,
        1e-12,
        "linear term",
    );
    let law = law.constant(0.7);
    assert_close(
        law.phase([0.01, 0.02, -0.04]),
        -1.0 + 0.7,
        1e-12,
        "linear + constant",
    );
}

#[test]
fn audit_configuration_phases_match_the_closed_form() {
    // The full steered-vortex audit law, in absolute grid coordinates:
    // phi_e = k * R_e + theta_e with R_e to the steered target and
    // theta_e about the array centre. Compared against the closed form
    // evaluated from centre-relative coordinates, as the harness did.
    let centre = [21.0e-3, 21.0e-3, 3.0e-3];
    let target = [25.0e-3, 21.0e-3, 33.0e-3];
    let array = PhasedArray::disc(centre, [0.0, 0.0, 1.0], 12.0e-3, 1.5e-3)
        .with_phase_law(PhaseLaw::new().focusing(target, K).helical(
            1,
            centre,
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
        ))
        .with_waveform(DriveWaveform::new(1.0e6, 0.02).with_ramp_periods(6.0));
    assert_eq!(array.element_count(), 197);
    for (phase, position) in array.phases().iter().zip(array.positions()) {
        let (x, y) = (position[0] - centre[0], position[1] - centre[1]);
        let r = ((x - 4.0e-3).powi(2) + y.powi(2) + (30.0e-3_f64).powi(2)).sqrt();
        let theta = if x == 0.0 && y == 0.0 {
            0.0
        } else {
            y.atan2(x)
        };
        assert_close(*phase, K * r + theta, 1e-9, "audit closed-form phase");
    }
}

#[test]
fn wavenumber_helper_matches_the_campaign_constant() {
    assert_close(wavenumber(1.0e6, 1500.0), K, 1e-9, "k at 1 MHz in water");
}
