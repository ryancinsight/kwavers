//! Value tests for the lossless plane-wave harmonic amplitudes.

use super::{fubini_harmonic_amplitude, sawtooth_harmonic_amplitude, sawtooth_harmonic_spectrum};
use kwavers_math::jn;
use std::f64::consts::PI;

/// Independent reference: the Fourier sine coefficient of the weak-shock
/// waveform, `Bₙ = (2/π)∫₀^π P(θ) sin(nθ) dθ`, written in the Earnshaw phase
/// `Φ` (`P = sin Φ`, `θ = Φ − σ sin Φ`, shock at `θ = 0` by odd symmetry)
/// and integrated by composite Simpson. This is the un-integrated-by-parts
/// form of the expression the production code evaluates, with a different
/// quadrature and root finder (Blackstock 1966, eq. 7 ff.).
fn fourier_reference(n: u32, sigma: f64) -> f64 {
    let mut phi_sh = 0.0;
    if sigma > 1.0 {
        let (mut lo, mut hi) = (1e-12_f64, PI);
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if mid - sigma * mid.sin() < 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        phi_sh = 0.5 * (lo + hi);
    }
    let nf = f64::from(n);
    let f = |p: f64| p.sin() * (nf * (p - sigma * p.sin())).sin() * (1.0 - sigma * p.cos());
    let steps = 40_000;
    let h = (PI - phi_sh) / f64::from(steps);
    let mut acc = f(phi_sh) + f(PI);
    for k in 1..steps {
        let w = if k % 2 == 1 { 4.0 } else { 2.0 };
        acc += w * f(phi_sh + f64::from(k) * h);
    }
    2.0 / PI * acc * h / 3.0
}

/// Pre-shock the function is the closed-form Fubini series 2Jₙ(nσ)/(nσ)
/// (Hamilton & Blackstock 1998, §4.3).
#[test]
fn pre_shock_is_fubini_series() {
    for n in 1..=5_u32 {
        for &sigma in &[0.1, 0.5, 0.9, 1.0] {
            let nf = f64::from(n);
            let expected = 2.0 * jn(n as usize, nf * sigma) / (nf * sigma);
            let got = fubini_harmonic_amplitude(n, sigma);
            assert!((got - expected).abs() < 1e-12, "B{n}({sigma}) = {got}");
        }
    }
    assert!((fubini_harmonic_amplitude(1, 0.0) - 1.0).abs() < 1e-15);
    assert_eq!(fubini_harmonic_amplitude(3, 0.0), 0.0);
}

/// Past the shock the amplitude follows Blackstock's (1966) exact lossless
/// solution: continuous through σ = 1 (no jump to the sawtooth's B₁ = 1) and
/// matching the independent Fourier reference in the connection region.
#[test]
fn post_shock_matches_blackstock_connection() {
    // Continuity at the shock: B₁(1⁺) → 2·J₁(1) ≈ 0.8801, not 1.
    let at_shock = fubini_harmonic_amplitude(1, 1.0);
    let just_past = fubini_harmonic_amplitude(1, 1.0 + 1e-9);
    assert!(
        (just_past - at_shock).abs() < 1e-6,
        "{just_past} vs {at_shock}"
    );
    // Hand-checked values (Simpson, 2·10⁴ panels): B₁(2) = 0.647185,
    // B₂(1.5) = 0.348602, B₅(1.5) = 0.130987, B₁(3) = 0.494324.
    for &(n, sigma, value) in &[
        (1_u32, 2.0, 0.647_185),
        (2, 1.5, 0.348_602),
        (5, 1.5, 0.130_987),
        (1, 3.0, 0.494_324),
    ] {
        let got = fubini_harmonic_amplitude(n, sigma);
        assert!(
            (got - value).abs() < 2e-6,
            "B{n}({sigma}) = {got}, want {value}"
        );
        let reference = fourier_reference(n, sigma);
        assert!(
            (got - reference).abs() < 1e-8,
            "B{n}({sigma}): {got} vs {reference}"
        );
    }
}

/// Far past the shock the exact solution relaxes onto the Fay sawtooth
/// 2/(n(1+σ)) (Hamilton & Blackstock 1998, §4.4.2).
#[test]
fn old_age_tends_to_fay_sawtooth() {
    for n in 1..=4_u32 {
        let got = fubini_harmonic_amplitude(n, 50.0);
        let fay = sawtooth_harmonic_amplitude(n, 50.0);
        assert!(
            (got - fay).abs() / fay < 1e-4,
            "B{n}(50) = {got} vs Fay {fay}"
        );
    }
    assert_eq!(fubini_harmonic_amplitude(1, f64::INFINITY), 0.0);
}

/// One domain for every caller: n = 0 is the (zero) DC term of a zero-mean
/// wave, and a negative or NaN σ has no physical meaning.
#[test]
fn domain_is_explicit() {
    assert_eq!(fubini_harmonic_amplitude(0, 0.5), 0.0);
    assert_eq!(fubini_harmonic_amplitude(0, 2.0), 0.0);
    assert!(fubini_harmonic_amplitude(1, -0.5).is_nan());
    assert!(fubini_harmonic_amplitude(2, f64::NAN).is_nan());
}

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

/// Very high harmonics past the shock, where 2n(1+σ) exceeds the 2²⁰ panel
/// cap: the large-n expansion 2·P_sh/(nπ)·(1 + 1/(n²D³)) of Blackstock's
/// (1966) integral replaces an under-resolved quadrature. References are
/// 4- to 8-fold finer composite Gauss–Legendre evaluations of the same
/// integral (NumPy, 4·10⁷ panels): B(5·10⁶, 1.01) = 3.07716403231724e-8,
/// B(10⁶, 2) = 6.033545644017488e-7. The capped quadrature was 4.9·10⁻⁴ off
/// at the first.
#[test]
fn very_high_harmonics_use_the_shock_expansion() {
    for &(n, sigma, value) in &[
        (5_000_000_u32, 1.01, 3.077_164_032_317_24e-8),
        (1_000_000, 2.0, 6.033_545_644_017_488e-7),
    ] {
        let got = fubini_harmonic_amplitude(n, sigma);
        assert!(
            ((got - value) / value).abs() < 1e-9,
            "B{n}({sigma}) = {got:e}, want {value:e}"
        );
    }
    // Continuity across the switch at σ = 2: 2n(1+σ) = 2²⁰ between n =
    // 174 762 (quadrature) and 174 763 (expansion); n·Bₙ is flat there.
    let below = 174_762.0 * fubini_harmonic_amplitude(174_762, 2.0);
    let above = 174_763.0 * fubini_harmonic_amplitude(174_763, 2.0);
    assert!(((above - below) / below).abs() < 1e-9, "{below} vs {above}");
    // σ ≫ 1: the shock amplitude is π/(1+σ), so B₁ → Fay's 2/(1+σ)
    // (Hamilton & Blackstock 1998, §4.4.2) without losing it to the
    // rounding of Φ_sh ≈ π.
    let sigma = 1e9;
    let fay = sawtooth_harmonic_amplitude(1, sigma);
    let got = fubini_harmonic_amplitude(1, sigma);
    assert!(((got - fay) / fay).abs() < 1e-9, "{got:e} vs Fay {fay:e}");
}
