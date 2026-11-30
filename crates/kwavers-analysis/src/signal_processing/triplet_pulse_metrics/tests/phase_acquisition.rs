use super::{coherent_das_envelope, TripletPulseGeometry};
use crate::signal_processing::triplet_pulse::combine_methods;
use leto::Array2;
use std::collections::BTreeSet;
use std::f64::consts::PI;

const SAMPLES: usize = 1800;
const N_ELEM: usize = 32;
const MANUFACTURED_HALF_WINDOW: usize = 31;
const MANUFACTURED_WINDOW: i32 = 63;
const MANUFACTURED_FUNDAMENTAL_BIN: i32 = 8;
const MANUFACTURED_FUNDAMENTAL_AMPLITUDE: f64 = 4.0;
const MANUFACTURED_SECOND_HARMONIC_AMPLITUDE: f64 = 2.0;
const MANUFACTURED_THIRD_HARMONIC_AMPLITUDE: f64 = 1.0;

/// Shared display scale for the manufactured image amplitudes.
///
/// Equality is assessed in the same 16-bit image representation used by the
/// reproducible five-view output. This is a product-level acceptance precision,
/// not a bound on the FFT implementation's floating-point error.
const MANUFACTURED_FULL_SCALE: f64 = 9.0;
const MANUFACTURED_IMAGE_LEVELS: f64 = 65_535.0;

fn nearest_manufactured_sample(time_s: f64, dt_s: f64) -> usize {
    (0..SAMPLES)
        .min_by(|left, right| {
            let left_time = f64::from(u32::try_from(*left).expect("sample index fits u32")) * dt_s;
            let right_time =
                f64::from(u32::try_from(*right).expect("sample index fits u32")) * dt_s;
            (left_time - time_s)
                .abs()
                .total_cmp(&(right_time - time_s).abs())
        })
        .expect("the sample range is non-empty")
}

fn manufactured_focal_sample(
    geometry: &TripletPulseGeometry,
    element: usize,
    x_m: f64,
    y_m: f64,
) -> usize {
    let receive_distance =
        (x_m - geometry.element_x_m[element]).hypot(y_m - geometry.element_depth_m);
    let time_s = geometry.transmit_delay_s(x_m, y_m) + receive_distance / geometry.sound_speed_m_s;
    nearest_manufactured_sample(time_s, geometry.dt_s)
}

/// Construct one separable manufactured phase record.
///
/// Each harmonic's phase is multiplied by its order to make its phase-cycle
/// cancellation an analytical identity. This is an oracle construction, not
/// an asserted constitutive law for a cavitation bubble.
fn manufactured_phase_record(
    geometry: &TripletPulseGeometry,
    x_m: f64,
    y_m: f64,
    transmit_phase_rad: f64,
) -> Array2<f64> {
    let mut record = Array2::zeros([N_ELEM, SAMPLES]);
    let angular_step =
        2.0 * PI * f64::from(MANUFACTURED_FUNDAMENTAL_BIN) / f64::from(MANUFACTURED_WINDOW);

    for element in 0..N_ELEM {
        // Alternating receive polarity makes the coherent aperture gain 1/2.
        // Taking the envelope before the aperture sum would instead produce a
        // gain of one and therefore fail the analytical amplitude check.
        let receive_gain = if element % 2 == 0 { 1.5 } else { -0.5 };
        let centre = i32::try_from(manufactured_focal_sample(geometry, element, x_m, y_m))
            .expect("focal sample fits i32");
        let half_window = i32::try_from(MANUFACTURED_HALF_WINDOW).expect("window radius fits i32");
        for offset in -half_window..=half_window {
            let angle = angular_step * f64::from(offset);
            let value = MANUFACTURED_FUNDAMENTAL_AMPLITUDE * (angle + transmit_phase_rad).cos()
                + MANUFACTURED_SECOND_HARMONIC_AMPLITUDE
                    * (2.0 * angle + 2.0 * transmit_phase_rad).cos()
                + MANUFACTURED_THIRD_HARMONIC_AMPLITUDE
                    * (3.0 * angle + 3.0 * transmit_phase_rad).cos();
            let sample = usize::try_from(centre + offset).expect("window lies within the record");
            record[[element, sample]] = receive_gain * value;
        }
    }
    record
}

fn manufactured_reconstructed_amplitude(
    record: &Array2<f64>,
    geometry: &TripletPulseGeometry,
    x_m: f64,
    y_m: f64,
) -> f64 {
    coherent_das_envelope(
        record.view(),
        geometry,
        &[x_m],
        &[y_m],
        MANUFACTURED_HALF_WINDOW,
    )
    .expect("manufactured record and geometry are valid")[[0, 0]]
}

fn manufactured_image_code(amplitude: f64) -> f64 {
    assert!((0.0..=MANUFACTURED_FULL_SCALE).contains(&amplitude));
    (amplitude / MANUFACTURED_FULL_SCALE * MANUFACTURED_IMAGE_LEVELS).round()
}

fn distance_from_code_boundary(amplitude: f64) -> f64 {
    let unrounded = amplitude / MANUFACTURED_FULL_SCALE * MANUFACTURED_IMAGE_LEVELS;
    (unrounded.fract() - 0.5).abs()
}

#[test]
fn manufactured_phase_cycling_and_coherent_das_match() {
    let geometry = TripletPulseGeometry::stage1().expect("stage-one geometry is valid");
    let x_m = geometry.transmit_origin_x_m;
    let y_m = 20.0e-3;

    let focal_samples: BTreeSet<_> = (0..N_ELEM)
        .map(|element| manufactured_focal_sample(&geometry, element, x_m, y_m))
        .collect();
    assert!(
        focal_samples.len() > 1,
        "the manufactured aperture must exercise per-element receive delays"
    );

    let phase_zero = manufactured_phase_record(&geometry, x_m, y_m, 0.0);
    let phase_one_twenty = manufactured_phase_record(&geometry, x_m, y_m, 2.0 * PI / 3.0);
    let phase_two_forty = manufactured_phase_record(&geometry, x_m, y_m, 4.0 * PI / 3.0);
    let phase_one_eighty = manufactured_phase_record(&geometry, x_m, y_m, PI);
    let methods = combine_methods(
        phase_zero.view(),
        phase_one_twenty.view(),
        phase_two_forty.view(),
        phase_one_eighty.view(),
    )
    .expect("the four phase records have one shape");

    let coherent_gain = 0.5;
    let expected = [
        coherent_gain
            * (MANUFACTURED_FUNDAMENTAL_AMPLITUDE
                + MANUFACTURED_SECOND_HARMONIC_AMPLITUDE
                + MANUFACTURED_THIRD_HARMONIC_AMPLITUDE),
        coherent_gain * MANUFACTURED_SECOND_HARMONIC_AMPLITUDE,
        coherent_gain * MANUFACTURED_THIRD_HARMONIC_AMPLITUDE,
    ];
    let measured = [
        manufactured_reconstructed_amplitude(&methods.one_pulse, &geometry, x_m, y_m),
        manufactured_reconstructed_amplitude(&methods.pulse_inversion, &geometry, x_m, y_m),
        manufactured_reconstructed_amplitude(&methods.triplet_pulse, &geometry, x_m, y_m),
    ];
    assert_eq!(
        expected.map(manufactured_image_code),
        [25_486.0, 7_282.0, 3_641.0]
    );
    for (method, (actual, analytical)) in ["1P", "PI", "3P"]
        .into_iter()
        .zip(measured.into_iter().zip(expected))
    {
        // The three exact rational locations are 25485 5/6, 7281 2/3,
        // and 3640 5/6 codes. Their minimum boundary distance is 1/6;
        // one seventh is the conservative binary-representation check.
        assert!(
            distance_from_code_boundary(analytical) >= 1.0 / 7.0,
            "{method} analytical value lies on a code boundary"
        );
        assert_eq!(
            manufactured_image_code(actual),
            manufactured_image_code(analytical),
            "{method} envelope {actual:.16e}, analytical {analytical:.16e}"
        );
    }

    // A duplicated 0-degree record in the 120-degree slot is a physically
    // invalid acquisition. Its non-cancelling harmonics provide a negative
    // control that cannot satisfy the triplet analytical value by accident.
    let malformed = combine_methods(
        phase_zero.view(),
        phase_zero.view(),
        phase_two_forty.view(),
        phase_one_eighty.view(),
    )
    .expect("the malformed control retains a valid array shape");
    let malformed_triplet =
        manufactured_reconstructed_amplitude(&malformed.triplet_pulse, &geometry, x_m, y_m);
    let malformed_before_aperture = (4.0_f64.powi(2) + (3.0_f64).recip()).sqrt();
    let malformed_expected = coherent_gain * malformed_before_aperture;
    // The closed form maps to 14714.2527... codes, more than one fifth of
    // a code from the nearest rounding boundary.
    assert_eq!(manufactured_image_code(malformed_expected), 14_714.0);
    assert!(
        distance_from_code_boundary(malformed_expected) > 0.2,
        "malformed analytical value lies too close to a code boundary"
    );
    assert_eq!(
        manufactured_image_code(malformed_triplet),
        manufactured_image_code(malformed_expected),
        "malformed control {malformed_triplet:.16e}, analytical {malformed_expected:.16e}"
    );
    assert!(
        (malformed_triplet - expected[2]).abs() > 1.0,
        "malformed phase acquisition unexpectedly passes triplet cancellation"
    );
}
