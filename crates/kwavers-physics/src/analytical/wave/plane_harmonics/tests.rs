//! Value tests for the lossless plane-wave harmonic amplitudes.

use super::{
    fubini_harmonic_amplitude, sawtooth_harmonic_amplitude, sawtooth_harmonic_spectrum,
};

/// The sawtooth harmonics decay as 1/n (the defining sawtooth signature):
/// Bₙ/B₁ = 1/n exactly, at any σ.
#[test]
fn sawtooth_harmonics_decay_as_inverse_n() {
    for &sigma in &[1.0, 3.0, 9.0] {
        let b1 = sawtooth_harmonic_amplitude(1, sigma);
        for n in 1..=8 {
            let bn = sawtooth_harmonic_amplitude(n, sigma);
            assert!(
                (bn / b1 - 1.0 / f64::from(n)).abs() < 1e-12,
                "B{n}/B1 must be 1/{n} at σ={sigma}"
            );
        }
    }
}

/// The whole spectrum decays as 1/(1+σ) with distance, and matches the
/// closed form Bₙ = 2/(n(1+σ)).
#[test]
fn sawtooth_amplitude_decays_with_distance() {
    // B₁(σ) = 2/(1+σ): 1.0 at σ=1, 0.5 at σ=3, 0.2 at σ=9.
    assert!((sawtooth_harmonic_amplitude(1, 1.0) - 1.0).abs() < 1e-12);
    assert!((sawtooth_harmonic_amplitude(1, 3.0) - 0.5).abs() < 1e-12);
    assert!((sawtooth_harmonic_amplitude(1, 9.0) - 0.2).abs() < 1e-12);

    // Closed-form check over a few (n, σ).
    for (n, sigma) in [(2u32, 1.0), (3, 4.0), (5, 2.5)] {
        let expected = 2.0 / (f64::from(n) * (1.0 + sigma));
        assert!((sawtooth_harmonic_amplitude(n, sigma) - expected).abs() < 1e-12);
    }
}

/// Spectrum helper matches the per-harmonic function; degenerate inputs give 0.
#[test]
fn sawtooth_spectrum_and_degenerate() {
    let spec = sawtooth_harmonic_spectrum(4, 2.0);
    assert_eq!(spec.len(), 4);
    for (i, &v) in spec.iter().enumerate() {
        assert!((v - sawtooth_harmonic_amplitude(i as u32 + 1, 2.0)).abs() < 1e-15);
    }
    assert_eq!(sawtooth_harmonic_amplitude(0, 2.0), 0.0);
    assert_eq!(sawtooth_harmonic_amplitude(1, -2.0), 0.0); // 1+σ ≤ 0
    assert_eq!(sawtooth_harmonic_amplitude(1, f64::NAN), 0.0);
}

/// At the shock point σ=1 the exact fundamental is depleted (≈0.88) while
/// the sawtooth asymptote reads 1.0 — the sawtooth over-predicts in the
/// connection region 1 ≲ σ ≲ 3 (Blackstock 1966).
#[test]
fn fay_fubini_connection_at_shock() {
    let fubini_b1 = fubini_harmonic_amplitude(1, 1.0); // 2·J1(1) ≈ 0.880
    let sawtooth_b1 = sawtooth_harmonic_amplitude(1, 1.0); // 1.0
    assert!((fubini_b1 - 0.8801).abs() < 1e-3, "fubini B1={fubini_b1}");
    assert!((sawtooth_b1 - 1.0).abs() < 1e-12);
    assert!(sawtooth_b1 > fubini_b1, "sawtooth over-predicts near σ=1");
}
