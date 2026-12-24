use super::*;
use kwavers_math::harmonics::{spherical_harmonic, Azimuth, PolarAngle};

fn wave(n: usize, m: isize, a: f64) -> Vec<Complex64> {
    (0..n)
        .map(|i| Complex64::from_polar(a, TAU * (i as f64 / n as f64) * m as f64))
        .collect()
}

#[test]
fn apollo_basis_recovers_signed_charge_and_null() {
    let mut ws = VortexWorkspace::new(64).unwrap();
    for m in [-5, 0, 3] {
        let ring: Vec<_> = (0..64)
            .map(|i| {
                spherical_harmonic(
                    7,
                    m,
                    PolarAngle::from_radians(0.7),
                    Azimuth::from_radians(TAU * i as f64 / 64.0),
                )
            })
            .collect();
        let r = ws.analyze(&ring, ring[0] * 0.01, m).unwrap();
        assert!((r.purity - 1.0).abs() < 1e-13);
        assert!((r.winding.unwrap() - m as f64).abs() < 1e-13);
        assert!((r.null_depth_db + 40.0).abs() < 1e-12);
    }
}

#[test]
fn synthetic_purity_includes_leakage_and_nyquist() {
    let mut ws = VortexWorkspace::new(32).unwrap();
    let mixed: Vec<_> = wave(32, -2, 0.9125_f64.sqrt())
        .iter()
        .zip(wave(32, 16, 0.0875_f64.sqrt()))
        .map(|(&a, b)| a + b)
        .collect();
    for scale in [1.0, 1e-250, 1e250] {
        let ring: Vec<_> = mixed.iter().map(|&z| z * scale).collect();
        let r = ws.analyze(&ring, Complex64::default(), -2).unwrap();
        assert!((r.purity - 0.9125).abs() < 1e-13);
        assert!((r.modal_fractions[16] - 0.0875).abs() < 1e-13);
        assert_eq!(r.null_depth_db, f64::NEG_INFINITY);
    }
}

#[test]
fn annular_power_is_incoherent_and_workspace_resets() {
    let mut ws = VortexWorkspace::new(17).unwrap();
    let mut rings = wave(17, 1, 1.0);
    rings.extend(wave(17, 1, -1.0));
    rings.extend(wave(17, -3, 2.0));
    let r = ws.analyze(&rings, Complex64::default(), 1).unwrap();
    assert!((r.purity - 4.0 / 24.0).abs() < 1e-13);
    assert_eq!(r.peak_ring, 2);
    assert!((r.winding.unwrap() + 3.0).abs() < 1e-13);
    let r = ws
        .analyze(&wave(17, 8, 1.0), Complex64::default(), 8)
        .unwrap();
    assert!((r.purity - 1.0).abs() < 1e-13);
}

#[test]
fn every_bin_matches_an_independent_direct_dft() {
    for n in [7, 16, 45, 64] {
        let data: Vec<_> = (0..3 * n)
            .map(|i| Complex64::new((i as f64 * 0.19).sin(), (i as f64 * 0.71).cos()))
            .collect();
        let mut ws = VortexWorkspace::new(n).unwrap();
        let r = ws.analyze(&data, Complex64::default(), 0).unwrap();
        let mut expected = vec![0.0; n];
        for (k, p) in expected.iter_mut().enumerate() {
            for (j, row) in data.chunks_exact(n).enumerate() {
                let mut c = Complex64::default();
                for (i, &z) in row.iter().enumerate() {
                    c += z * Complex64::from_polar(1.0, -TAU * (i * k) as f64 / n as f64);
                }
                *p += (2 * j + 1) as f64 * c.norm_sqr();
            }
        }
        let sum: f64 = expected.iter().sum();
        for (&p, q) in r.modal_fractions.iter().zip(expected) {
            assert!((p - q / sum).abs() < 2e-13);
        }
    }
}

#[test]
fn invalid_fields_and_ambiguous_winding() {
    let zero = Complex64::default();
    let one = Complex64::new(1.0, 0.0);
    let nan = Complex64::new(0.0, f64::NAN);
    assert!(VortexWorkspace::new(2).is_err());
    let mut ws = VortexWorkspace::new(4).unwrap();
    for (row, core, m, err) in [
        (&[one; 3][..], zero, 0, VortexError::Shape),
        (&[one; 4], zero, -2, VortexError::Charge),
        (&[one; 4], zero, isize::MIN, VortexError::Charge),
        (&[nan; 4], zero, 0, VortexError::NonFinite),
        (&[one; 4], nan, 0, VortexError::NonFinite),
        (&[zero; 4], zero, 0, VortexError::ZeroPower),
    ] {
        assert_eq!(ws.analyze(row, core, m).unwrap_err(), err);
    }
    for other in [zero, -one] {
        let report = ws.analyze(&[one, one, one, other], zero, 0).unwrap();
        assert!(report.winding.is_none());
    }
}

#[test]
fn finite_core_at_both_float_extremes() {
    let mut ws = VortexWorkspace::new(8).unwrap();
    for value in [f64::MAX, f64::from_bits(1)] {
        let z = Complex64::new(value, value);
        let report = ws.analyze(&[z; 8], z, 0).unwrap();
        assert!(report.null_depth_db.abs() < 1e-12);
        assert!((report.purity - 1.0).abs() < 1e-12);
    }
}
