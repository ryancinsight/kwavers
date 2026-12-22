//! Independent signed-mode and dynamic-range checks.
use apollo::Complex64 as C;
use kwavers_analysis::signal_processing::azimuthal::ring_spectrum;
use std::f64::consts::TAU;

const ZERO: C = C::new(0.0, 0.0);
fn wave(m: i32, theta: f64, amplitude: f64) -> C {
    let phase = f64::from(m) * theta;
    C::new(amplitude * phase.cos(), amplitude * phase.sin())
}

#[test]
fn signed_charges_full_denominator_and_scale_invariance() {
    for n in [15, 16] {
        for scale in [1e-200, 1.0, 1e200] {
            let samples: Vec<_> = (0..n)
                .map(|i| {
                    let angle = TAU * f64::from(i) / f64::from(n);
                    wave(-2, angle, 2.0 * scale) + wave(1, angle, scale)
                })
                .collect();
            let result = ring_spectrum(&samples, ZERO).expect("finite mixture");
            assert!((result.purity(-2).expect("resolved") - 0.8).abs() < 1e-12);
            assert!((result.purity(1).expect("resolved") - 0.2).abs() < 1e-12);
            assert!((result.fractions().iter().sum::<f64>() - 1.0).abs() < 1e-12);
            assert!((result.winding.expect("resolved") + 2.0).abs() < 1e-12);
            assert!(result.purity(-8).is_none() && result.purity(8).is_none());
            assert!(result.purity(i32::MIN).is_none());
            assert_eq!(result.null_depth_db, f64::NEG_INFINITY);
        }
    }
}

#[test]
fn invalid_and_ambiguous_rings() {
    let one = C::new(1.0, 0.0);
    let nan = C::new(f64::NAN, 0.0);
    for ring in [&[ZERO; 4][..], &[one; 2], &[one, nan, one]] {
        assert!(ring_spectrum(ring, ZERO).is_err());
    }
    assert!(ring_spectrum(&[one; 4], nan).is_err());
    assert!(ring_spectrum(&[one, ZERO, one], ZERO)
        .expect("partial null")
        .winding
        .is_none());
    let nyquist = ring_spectrum(&[one, -one, one, -one], ZERO).expect("Nyquist");
    assert!(nyquist.winding.is_none());
    assert!(nyquist.purity(2).is_none());
    assert!((nyquist.fractions()[2] - 1.0).abs() < 1e-12);
}

#[test]
fn core_and_ring_use_the_same_magnitude_scale() {
    let eta = f64::from_bits(1);
    for a in [eta, 1e-300, 1.0, 1e300] {
        let p = C::new(a, a);
        let result = ring_spectrum(&[p; 8], p).expect("constant ring");
        assert!(result.null_depth_db.abs() < 1e-12);
        assert!((result.purity(0).expect("DC") - 1.0).abs() < 1e-12);
        assert!(result.mean_amplitude > 0.0);
    }
    assert!(ring_spectrum(&[C::new(eta, 0.0), ZERO, ZERO], ZERO).is_err());
}
