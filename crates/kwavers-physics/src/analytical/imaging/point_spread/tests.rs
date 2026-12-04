use super::axial_psf_rect;
use super::lateral_psf_sinc2;
use super::lateral_resolution_m;
use super::pw_compounding_lateral_psf;
use kwavers_core::constants::fundamental::SOUND_SPEED_WATER_SIM;
use kwavers_core::constants::numerical::MHZ_TO_HZ;

#[test]
fn lateral_psf_peak_at_zero() {
    let psf = lateral_psf_sinc2(&[0.0], 2.0, 1e-3);
    assert!((psf[0] - 1.0).abs() < 1e-12);
}

#[test]
fn axial_psf_peak_at_zero() {
    let psf = axial_psf_rect(&[0.0], SOUND_SPEED_WATER_SIM, 5.0 * MHZ_TO_HZ);
    assert!((psf[0] - 1.0).abs() < 1e-12);
}

#[test]
fn lateral_psf_decreases_away_from_axis() {
    let lam = SOUND_SPEED_WATER_SIM / (2.0 * MHZ_TO_HZ);
    let psf = lateral_psf_sinc2(&[0.0, 0.5e-3, 1e-3], 2.0, lam);
    assert!(psf[0] > psf[1] && psf[1] > psf[2]);
}

#[test]
fn measured_lateral_width_matches_resolution_for_single_and_compounded_apertures() {
    let f_number = 2.0;
    let wavelength = 0.3e-3;
    let expected = lateral_resolution_m(f_number, wavelength);

    // Bisect the positive half of the main lobe and double the crossing
    // position to measure the full width at half maximum.
    let width = |profile: &dyn Fn(f64) -> f64| {
        let (mut lo, mut hi) = (0.0, f_number * wavelength);
        for _ in 0..40 {
            let midpoint = (lo + hi) / 2.0;
            if profile(midpoint) > 0.5 {
                lo = midpoint;
            } else {
                hi = midpoint;
            }
        }
        lo + hi
    };

    let single = width(&|x| lateral_psf_sinc2(&[x], f_number, wavelength)[0]);
    // lateral_resolution_m rounds the numerical sinc² constant to 0.886.
    assert!((single / expected - 1.0).abs() < 2.0e-4);

    for angles in [1, 4, 9] {
        let compounded =
            width(&|x| pw_compounding_lateral_psf(&[x], angles, f_number, wavelength)[0]);
        assert!((compounded * (angles as f64).sqrt() / single - 1.0).abs() < 1e-9);
    }
}

#[test]
fn lateral_resolution_positive() {
    let lam = SOUND_SPEED_WATER_SIM / (3.5 * MHZ_TO_HZ);
    let dx = lateral_resolution_m(2.0, lam);
    assert!(dx > 0.0 && dx < 1e-3);
}
