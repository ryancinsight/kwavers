//! Tests for the phased-array abstraction.
//!
//! The phase-law tests pin the sign and azimuth conventions against
//! hand-computed values: each fails if the focusing sign flips (the
//! array-validation anti-focusing error) or if the helical azimuth is
//! measured about the wrong centre or with the wrong handedness. The
//! lowering tests pin the solver's Fortran point ordering: each fails if
//! slots are emitted in element order or C order instead.

use super::{
    wavenumber, ArrayElement, Directivity, DriveWaveform, PhaseLaw, PhasedArray, RingSpec,
};
use kwavers_grid::Grid;
use kwavers_signal::SignalWindowType;
use std::f64::consts::{PI, TAU};

const K: f64 = TAU * 1.0e6 / 1500.0; // 1 MHz in water

fn assert_close(actual: f64, expected: f64, tol: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= tol,
        "{what}: actual {actual}, expected {expected}, tol {tol}"
    );
}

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
fn waveform_ramp_matches_the_campaign_shape() {
    let wave = DriveWaveform::new(1.0e6, 0.02).with_ramp_periods(6.0);
    assert_close(wave.ramp(0.0), 0.0, 1e-15, "ramp start");
    assert_close(wave.ramp(3.0e-6), 0.5, 1e-12, "ramp midpoint (3 of 6 us)");
    assert_close(wave.ramp(6.0e-6), 1.0, 1e-15, "ramp end");
    assert_close(wave.ramp(20.0e-6), 1.0, 1e-15, "ramp after end");
    // No-ramp waveform samples the bare sinusoid.
    let bare = DriveWaveform::new(1.0e6, 2.0);
    assert_close(
        bare.sample(0.25e-6, 0.0),
        2.0,
        1e-12,
        "quarter-period sample",
    );
    assert_close(
        bare.sample(0.0, PI / 2.0),
        2.0,
        1e-12,
        "phase offset sample",
    );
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

fn small_grid() -> Grid {
    Grid::new(4, 4, 4, 1.0e-3, 1.0e-3, 1.0e-3).unwrap()
}

#[test]
fn lowering_orders_slots_in_solver_fortran_order() {
    // Elements deliberately listed out of order: A at cell (2,0,0),
    // B at cell (0,0,1), C at cell (1,1,0). Fortran order (k, j, i)
    // sorts A (k=0,j=0), C (k=0,j=1), B (k=1). Distinct phase offsets
    // make each slot identifiable from its t = 0 sample.
    let elements = vec![
        ArrayElement::new([2.0e-3, 0.0, 0.0]).with_phase_offset(0.3), // A
        ArrayElement::new([0.0, 0.0, 1.0e-3]).with_phase_offset(1.1), // B
        ArrayElement::new([1.0e-3, 1.0e-3, 0.0]).with_phase_offset(2.0), // C
    ];
    let array = PhasedArray::new(elements, PhaseLaw::new(), DriveWaveform::new(1.0e6, 2.0));
    let grid = small_grid();

    let slots = array.slots(&grid).unwrap();
    let cells: Vec<(usize, usize, usize)> = slots.iter().map(|slot| slot.cell).collect();
    assert_eq!(cells, vec![(2, 0, 0), (1, 1, 0), (0, 0, 1)]);

    let source = array.to_grid_source(&grid, 1.0e-8, 4).unwrap();
    let signal = source.u_signal.unwrap();
    assert_eq!(signal.shape(), [3, 3, 4]);
    // t = 0 sample of slot s is amplitude * sin(phase of its element).
    assert_close(signal[[2, 0, 0]], 2.0 * 0.3_f64.sin(), 1e-12, "slot 0 = A");
    assert_close(signal[[2, 1, 0]], 2.0 * 2.0_f64.sin(), 1e-12, "slot 1 = C");
    assert_close(signal[[2, 2, 0]], 2.0 * 1.1_f64.sin(), 1e-12, "slot 2 = B");
    // Default normals are +z: x/y components carry nothing.
    assert_close(signal[[0, 0, 0]], 0.0, 1e-15, "x component");
    assert_close(signal[[1, 0, 0]], 0.0, 1e-15, "y component");
    let mask = source.u_mask.unwrap();
    assert_eq!(mask[[2, 0, 0]], 1.0);
    assert_eq!(mask[[1, 1, 0]], 1.0);
    assert_eq!(mask[[0, 0, 1]], 1.0);
    assert_eq!(mask[[0, 0, 0]], 0.0);
}

#[test]
fn lowering_splits_the_signal_along_the_element_normal() {
    let elements = vec![ArrayElement::new([1.0e-3, 1.0e-3, 1.0e-3]).with_normal([0.0, 0.6, 0.8])];
    let array = PhasedArray::new(elements, PhaseLaw::new(), DriveWaveform::new(1.0e6, 1.0));
    // With dt = 0.25 us, sample 1 sits at the sinusoid's peak (1.0).
    let source = array.to_grid_source(&small_grid(), 0.25e-6, 2).unwrap();
    let signal = source.u_signal.unwrap();
    assert_close(signal[[0, 0, 1]], 0.0, 1e-12, "x split");
    assert_close(signal[[1, 0, 1]], 0.6, 1e-12, "y split");
    assert_close(signal[[2, 0, 1]], 0.8, 1e-12, "z split");
}

#[test]
fn lowering_sums_elements_that_share_a_cell() {
    let elements = vec![
        ArrayElement::new([1.0e-3, 0.0, 0.0]),
        ArrayElement::new([1.0e-3, 0.0, 0.0]).with_amplitude(2.0),
    ];
    let array = PhasedArray::new(elements, PhaseLaw::new(), DriveWaveform::new(1.0e6, 1.0));
    let source = array.to_grid_source(&small_grid(), 0.25e-6, 2).unwrap();
    let signal = source.u_signal.unwrap();
    assert_eq!(signal.shape(), [3, 1, 2]);
    // Peak sample: (1 + 2) * 1.0 into the shared slot.
    assert_close(signal[[2, 0, 1]], 3.0, 1e-12, "summed slot");
}

#[test]
fn pressure_lowering_uses_the_same_point_order() {
    let elements = vec![
        ArrayElement::new([0.0, 0.0, 1.0e-3]).with_phase_offset(1.1),
        ArrayElement::new([2.0e-3, 0.0, 0.0]).with_phase_offset(0.3),
    ];
    let array = PhasedArray::new(elements, PhaseLaw::new(), DriveWaveform::new(1.0e6, 2.0));
    let source = array
        .to_pressure_grid_source(&small_grid(), 1.0e-8, 2)
        .unwrap();
    let signal = source.p_signal.unwrap();
    assert_eq!(signal.shape(), [2, 2]);
    // (2,0,0) has k = 0 and precedes (0,0,1) with k = 1.
    assert_close(
        signal[[0, 0]],
        2.0 * 0.3_f64.sin(),
        1e-12,
        "pressure slot 0",
    );
    assert_close(
        signal[[1, 0]],
        2.0 * 1.1_f64.sin(),
        1e-12,
        "pressure slot 1",
    );
}

#[test]
fn lowering_rejects_empty_out_of_grid_and_bad_timing() {
    let grid = small_grid();
    let empty = PhasedArray::new(Vec::new(), PhaseLaw::new(), DriveWaveform::new(1.0e6, 1.0));
    assert!(empty.to_grid_source(&grid, 1.0e-8, 4).is_err());

    let outside = PhasedArray::from_positions(
        [[10.0e-3, 0.0, 0.0]],
        PhaseLaw::new(),
        DriveWaveform::new(1.0e6, 1.0),
    );
    assert!(outside.to_grid_source(&grid, 1.0e-8, 4).is_err());

    let ok = PhasedArray::from_positions(
        [[1.0e-3, 0.0, 0.0]],
        PhaseLaw::new(),
        DriveWaveform::new(1.0e6, 1.0),
    );
    assert!(ok.to_grid_source(&grid, 0.0, 4).is_err());
    assert!(ok.to_grid_source(&grid, 1.0e-8, 0).is_err());
    assert!(ok.to_grid_source(&grid, 1.0e-8, 4).is_ok());
}

#[test]
fn wavenumber_helper_matches_the_campaign_constant() {
    assert_close(wavenumber(1.0e6, 1500.0), K, 1e-9, "k at 1 MHz in water");
}

#[test]
fn piston_preserves_signed_sidelobes_through_both_grid_paths() {
    let piston = Directivity::Piston {
        ka: 5.135_622_301_840_683,
    };
    let peak = -0.132_279_487_396_100_04;
    assert_eq!(piston.weight(1.0), 1.0);
    assert_eq!(piston.weight(-0.1), 0.0);
    assert_close(piston.weight(0.0), peak, 1e-8, "first sidelobe");
    let array =
        PhasedArray::from_positions([[0.0; 3]], PhaseLaw::new(), DriveWaveform::new(1.0e6, 2.0))
            .with_directivity_target([0.01, 0.0, 0.0])
            .with_directivity(piston);
    let pressure = array
        .to_pressure_grid_source(&small_grid(), 0.25e-6, 2)
        .unwrap();
    let velocity = array.to_grid_source(&small_grid(), 0.25e-6, 2).unwrap();
    assert_close(
        pressure.p_signal.unwrap()[[0, 1]],
        2.0 * peak,
        1e-8,
        "signed pressure",
    );
    assert_close(
        velocity.u_signal.unwrap()[[2, 0, 1]],
        2.0 * peak,
        1e-8,
        "signed normal velocity",
    );
}

#[test]
fn piston_uses_the_focusing_target_and_element_radius() {
    let array = PhasedArray::from_positions(
        [[0.0; 3]],
        PhaseLaw::new().focusing([3.0, 0.0, 4.0], K),
        DriveWaveform::new(1e6, 1.0),
    )
    .with_directivity(Directivity::Piston { ka: 5.0 / 3.0 });
    assert_close(
        array.effective_amplitude(0),
        0.880_101_171_489_867,
        1e-9,
        "2 J1(1)",
    );
}

#[test]
fn invalid_piston_is_rejected_before_grid_lowering() {
    for ka in [-1.0, f64::NAN, f64::INFINITY] {
        let array =
            PhasedArray::from_positions([[0.0; 3]], PhaseLaw::new(), DriveWaveform::new(1e6, 1.0))
                .with_directivity(Directivity::Piston { ka });
        assert!(array.to_grid_source(&small_grid(), 0.25e-6, 2).is_err());
        assert!(array
            .to_pressure_grid_source(&small_grid(), 0.25e-6, 2)
            .is_err());
    }
}
