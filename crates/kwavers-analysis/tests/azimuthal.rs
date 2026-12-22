//! Independent signed-mode, dynamic-range and archived PSTD plane checks.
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
fn archived_steered_vortex_case_b() {
    // Kwavers' 1 MHz direct phase-law audit. Interpolate real and imaginary
    // pressure separately, so a branch cut never enters the interpolation.
    let csv =
        include_str!("../../kwavers-physics/tests/fixtures/steered_vortex_caseB_plane_focal.csv");
    let mut grid = vec![ZERO; 140 * 140];
    for line in csv.lines().skip(1) {
        let mut fields = line
            .split(',')
            .map(|s| s.parse::<f64>().expect("numeric CSV"));
        let mut next = || fields.next().expect("four columns");
        let index = |mm: f64| ((mm + 21.0) / 0.3).round() as usize;
        let (ix, iy) = (index(next()), index(next()));
        let amplitude = next();
        grid[iy * 140 + ix] = wave(1, next().to_radians(), amplitude);
    }
    let sample = |x: f64, y: f64| {
        let (u, v) = ((x + 21.0) / 0.3, (y + 21.0) / 0.3);
        let j = v.floor() as usize * 140 + u.floor() as usize;
        let (s, t) = (u.fract(), v.fract());
        let row = |k: usize| grid[k] * (1.0 - s) + grid[k + 1] * s;
        row(j) * (1.0 - t) + row(j + 140) * t
    };
    let ring: Vec<_> = (0..256)
        .map(|i| {
            let theta = TAU * f64::from(i) / 256.0;
            sample(4.0 + 1.63 * theta.cos(), 0.1 + 1.63 * theta.sin())
        })
        .collect();
    let result = ring_spectrum(&ring, sample(4.0, 0.1)).expect("case B");
    // Independent NumPy FFT of the CSV, in the lab frame about (4,0.1) mm.
    assert!((result.purity(1).expect("m=1") - 0.729_602_488_002_467_5).abs() < 1e-10);
    assert!((result.purity(-1).expect("m=-1") - 0.006_998_172_451_196_954).abs() < 1e-10);
    assert!((result.winding.expect("winding") - 1.0).abs() < 1e-12);
    assert!((result.null_depth_db + 31.439_601_033_716_52).abs() < 1e-8);
    assert!((result.mean_amplitude - 5148.594_741_729_246).abs() < 1e-6);
}
