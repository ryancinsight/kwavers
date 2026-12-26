use super::*;
use kwavers_core::constants::fundamental::SOUND_SPEED_WATER_SIM;
use kwavers_core::constants::numerical::MHZ_TO_HZ;

fn config(n: usize, dx: f64) -> KZKConfig {
    KZKConfig {
        nx: n,
        ny: n,
        dx,
        frequency: MHZ_TO_HZ,
        c0: SOUND_SPEED_WATER_SIM,
        ..Default::default()
    }
}

fn wrap_phase(phase: f64) -> f64 {
    (phase + std::f64::consts::PI).rem_euclid(TWO_PI) - std::f64::consts::PI
}

/// #1430 regression: a plane-wave phasor (k_T = 0) keeps |P| = 1 and gains
/// exactly the phase k₀d at every distance, including d = 1.125 mm where the
/// former real-snapshot propagator returned cos(k₀d) ≈ 0.
#[test]
fn plane_wave_phasor_keeps_unit_magnitude() {
    let cfg = config(32, 0.2e-3);
    let k0 = TWO_PI * cfg.frequency / cfg.c0;
    let mut op = AngularSpectrum2D::new(&cfg);
    for distance in [1.0e-3, 1.125e-3, 1.5e-3, 10.0e-3] {
        let mut field = Array2::from_elem((cfg.nx, cfg.ny), Complex64::new(1.0, 0.0));
        op.propagate(&mut field.view_mut(), distance);
        for value in field.iter() {
            assert!((value.norm() - 1.0).abs() < 1e-12, "|P| = {}", value.norm());
            let phase_error = wrap_phase(value.arg() - k0 * distance);
            assert!(phase_error.abs() < 1e-10, "phase error {phase_error}");
        }
    }
}

/// Gaussian-beam diffraction against the paraxial analytic solution.
///
/// For `P(r, 0) = exp(−r²/w₀²)` the on-axis field at the Rayleigh distance
/// `z_R = k₀w₀²/2` is `|P| = w₀/w(z_R) = 1/√2` with Gouy phase `k₀z − π/4`
/// (Siegman, *Lasers* (1986) §17.1, eqs. 17.5–17.11). With k₀w₀ ≈ 12.6 the
/// exact angular spectrum departs from the paraxial beam by O(1/(k₀w₀)²) ≈ 0.6 %.
#[test]
fn gaussian_beam_matches_rayleigh_distance_solution() {
    let n = 128;
    let cfg = config(n, 0.2e-3);
    let k0 = TWO_PI * cfg.frequency / cfg.c0;
    let w0 = 3.0e-3;
    let z_r = 0.5 * k0 * w0 * w0;
    let mut op = AngularSpectrum2D::new(&cfg);

    let half = n as f64 / 2.0;
    let mut field = Array2::from_shape_fn((n, n), |[i, j]| {
        let x = (i as f64 - half) * cfg.dx;
        let y = (j as f64 - half) * cfg.dx;
        Complex64::new((-(x * x + y * y) / (w0 * w0)).exp(), 0.0)
    });
    let scratch_ptr = op.scratch.as_ptr();
    op.propagate(&mut field.view_mut(), z_r);
    assert_eq!(op.scratch.as_ptr(), scratch_ptr, "scratch must be reused");

    let centre = field[[n / 2, n / 2]];
    let expected = std::f64::consts::FRAC_1_SQRT_2;
    assert!(
        (centre.norm() - expected).abs() / expected < 0.01,
        "on-axis |P| at z_R = {}, expected {expected}",
        centre.norm()
    );
    let gouy_error = wrap_phase(centre.arg() - (k0 * z_r - std::f64::consts::FRAC_PI_4));
    assert!(gouy_error.abs() < 0.02, "Gouy phase error {gouy_error} rad");

    // Zero distance is the identity.
    let before = field.clone();
    op.propagate(&mut field.view_mut(), 0.0);
    for (a, b) in field.iter().zip(before.iter()) {
        assert!((*a - *b).norm() < 1e-12);
    }
}

/// A mode with `k_T > k₀` decays by the same factor over `d` and `−d`.
#[test]
fn evanescent_mode_decays_in_both_directions() {
    let cfg = config(32, 0.2e-3);
    let k0 = TWO_PI * cfg.frequency / cfg.c0;
    let kx = std::f64::consts::PI / cfg.dx;
    let expected = (-(kx * kx - k0 * k0).sqrt() * 1.0e-4).exp();
    let mut op = AngularSpectrum2D::new(&cfg);
    for distance in [1.0e-4, -1.0e-4] {
        let sign = |i: usize| if i.is_multiple_of(2) { 1.0 } else { -1.0 };
        let mut field =
            Array2::from_shape_fn([cfg.nx, cfg.ny], |[i, _]| Complex64::new(sign(i), 0.0));
        op.propagate(&mut field.view_mut(), distance);
        for value in field.iter() {
            assert!(
                (value.norm() - expected).abs() < 1e-14,
                "{distance}: {value:?}"
            );
        }
    }
}
