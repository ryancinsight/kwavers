//! Harmonic amplitudes of an initially sinusoidal, lossless plane wave.
//!
//! One normalised spectrum `Bₙ(σ) = |Pₙ|/P₀` at the shock-normalised distance
//! `σ = z/x̄` (`x̄ = ρ₀c₀³/(βωP₀)`), valid before and after shock formation,
//! plus the far-field Fay sawtooth asymptote.

use kwavers_math::jn;
use leto_ops::{CompositeQuadrature, GaussLegendre5, Quadrature};
use std::f64::consts::PI;

#[cfg(test)]
mod tests;

/// Normalised amplitude `Bₙ(σ)` of the nth harmonic of a lossless plane wave
/// that starts as `P₀ sin ωt`.
///
/// Before the shock forms (`0 ≤ σ ≤ 1`) this is the Fubini (1935) series
/// ```text
/// Bₙ(σ) = 2 Jₙ(nσ) / (nσ)
/// ```
/// (Hamilton & Blackstock 1998, *Nonlinear Acoustics*, §4.3). The Fubini
/// series assumes a single-valued waveform, so it is wrong past the shock.
/// For `σ > 1` this function evaluates Blackstock's (1966) exact weak-shock
/// solution, which places the shock at the zero crossing by odd symmetry:
/// ```text
/// Bₙ(σ) = 2/(nπ) · [ P_sh + ∫_{Φ_sh}^{π} cos(n(Φ − σ sin Φ)) cos Φ dΦ ]
/// Φ_sh = σ sin Φ_sh,   P_sh = sin Φ_sh
/// ```
/// It is continuous with the Fubini value at `σ = 1` and relaxes onto the Fay
/// sawtooth [`sawtooth_harmonic_amplitude`] `2/(n(1+σ))` for `σ ≳ 3`
/// (Blackstock 1966; Hamilton & Blackstock 1998, §4.4). Gluing the sawtooth
/// directly onto the Fubini series at `σ = 1` would jump the fundamental from
/// `2J₁(1) ≈ 0.880` to `1`.
///
/// # Very high harmonics
/// Past `σ = 1` the integral oscillates `n(1+σ)` times over `[Φ_sh, π]`. Once
/// that needs more than 2²⁰ quadrature panels (`n(1+σ) > 2¹⁹`) and
/// `n²D³ ≥ 10⁶`, with `D = 1 − σ cos Φ_sh = dθ/dΦ` at the shock, the integral
/// is replaced by its large-`n` expansion (two integrations by parts; the
/// `θ = π` end contributes nothing by symmetry):
/// ```text
/// Bₙ(σ) ≈ 2 P_sh/(nπ) · (1 + 1/(n² D³))
/// ```
/// the 1/n spectrum of a sawtooth whose jump is the Blackstock shock
/// amplitude `2 P_sh`. It is better than 10⁻⁹ relative wherever it is used
/// (checked against 2- to 64-fold finer quadrature) and tends to the Fay value
/// `2/(n(1+σ))` as `σ → ∞`. The Fay value itself is not used there: at high
/// `n` it is 17 % high at `σ = 1.7` and several-fold high just past `σ = 1`.
/// In the remaining corner, `n ≳ 10⁷` within about 10⁻³ of `σ = 1`, the
/// capped quadrature degrades to about 10⁻³ relative.
///
/// # Domain
/// * `n = 0` returns `0` (a zero-mean wave has no DC term).
/// * `σ < 0` or `σ = NaN` returns `NaN` (no physical distance).
/// * `σ = +∞` returns `0`.
///
/// # References
/// - Fubini, E. (1935). *Alta Frequenza* 4, 530–581.
/// - Blackstock, D. T. (1966). Connection between the Fay and Fubini
///   solutions for plane sound waves of finite amplitude. *J. Acoust. Soc.
///   Am.* 39(6), 1019–1026.
/// - Hamilton, M. F. & Blackstock, D. T. (1998). *Nonlinear Acoustics*,
///   Academic Press, §4.3–4.4.
#[must_use]
pub fn fubini_harmonic_amplitude(n: u32, sigma: f64) -> f64 {
    if sigma.is_nan() || sigma < 0.0 {
        return f64::NAN;
    }
    if n == 0 || sigma.is_infinite() {
        return 0.0;
    }
    let n_f = f64::from(n);
    if sigma <= 1.0 {
        let x = n_f * sigma;
        if x < 1e-15 {
            return if n == 1 { 1.0 } else { 0.0 };
        }
        return 2.0 / x * jn(n as usize, x);
    }
    let phi_sh = shock_phase(sigma);
    // P_sh = sin Φ_sh, taken from Φ_sh = σ sin Φ_sh: near Φ_sh → π (σ ≫ 1)
    // `sin` of the rounded phase loses the small shock amplitude π/(1+σ).
    let p_sh = phi_sh / sigma;
    // Phase n·θ = n(Φ − σ sin Φ) advances by at most n(1+σ)·h across a
    // panel of width h, so 2n(1+σ) panels keep each one under a quarter
    // wave, where 5-point Gauss–Legendre is accurate to ~1e-10.
    let wanted_panels = (2.0 * n_f * (1.0 + sigma)).ceil();
    let slope = 1.0 - sigma * phi_sh.cos();
    if wanted_panels > MAX_PANELS && n_f * n_f * slope.powi(3) >= ASYMPTOTIC_N2D3 {
        return 2.0 * p_sh / (n_f * PI) * (1.0 + 1.0 / (n_f * n_f * slope.powi(3)));
    }
    let panels = wanted_panels.clamp(32.0, MAX_PANELS) as usize;
    let integral = CompositeQuadrature::new(GaussLegendre5, panels).integrate(
        |phi: f64| (n_f * (phi - sigma * phi.sin())).cos() * phi.cos(),
        phi_sh,
        PI,
    );
    2.0 / (n_f * PI) * (p_sh + integral)
}

/// Most composite Gauss–Legendre panels one post-shock amplitude may use.
const MAX_PANELS: f64 = 1_048_576.0;

/// `n²D³` from which the two-term large-`n` expansion of the post-shock
/// integral is accurate to about 10⁻⁹ relative (its error falls as
/// `(n²D³)⁻²`).
const ASYMPTOTIC_N2D3: f64 = 1e6;

/// Earnshaw phase `Φ_sh ∈ (0, π)` of the shock for `σ > 1`: the non-zero root
/// of `Φ = σ sin Φ` (Blackstock 1966). `g(Φ) = Φ − σ sin Φ` is negative just
/// above 0 and equals π at π, so bisection brackets the single root.
fn shock_phase(sigma: f64) -> f64 {
    let (mut lo, mut hi) = (0.0_f64, PI);
    for _ in 0..64 {
        let mid = 0.5 * (lo + hi);
        if mid - sigma * mid.sin() < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Normalised harmonic spectrum `[B₁(σ), …, B_{n_max}(σ)]` of
/// [`fubini_harmonic_amplitude`] (index 0 ↔ n = 1).
#[must_use]
pub fn fubini_harmonic_spectrum(n_max: u32, sigma: f64) -> Vec<f64> {
    (1..=n_max)
        .map(|n| fubini_harmonic_amplitude(n, sigma))
        .collect()
}

/// Normalised amplitude of the nth harmonic in the **post-shock sawtooth (Fay)
/// region**, the far-field asymptote of [`fubini_harmonic_amplitude`].
///
/// Past shock formation (σ ≥ 1) the lossless plane wave becomes a sawtooth whose
/// slope — and hence amplitude — decays as `1/(1+σ)` (energy lost at the shock).
/// The Fourier series of that sawtooth gives
/// ```text
/// Bₙ(σ) = 2 / (n·(1+σ))     (σ ≳ 3)
/// ```
/// so every harmonic decays as `1/n` (the sawtooth signature) and the whole
/// spectrum decays as `1/(1+σ)` with distance. In the connection region
/// `1 ≤ σ ≲ 3` it over-predicts (e.g. `B₁(1) = 1` against the exact `0.880`);
/// use [`fubini_harmonic_amplitude`] there.
///
/// # Arguments
/// * `n` – harmonic number (n ≥ 1; `n = 0` returns 0)
/// * `sigma` – normalised distance σ = z/z_s (sawtooth region σ ≳ 3)
///
/// # Reference
/// Blackstock (1966), *J. Acoust. Soc. Am.* 39, 1019 (Fay–Fubini connection);
/// Hamilton & Blackstock (1998) *Nonlinear Acoustics*, §4.4 (sawtooth region).
#[must_use]
pub fn sawtooth_harmonic_amplitude(n: u32, sigma: f64) -> f64 {
    let denom = (1.0 + sigma) * f64::from(n);
    let valid = denom.is_finite() && denom > 0.0;
    if n == 0 || !valid {
        return 0.0;
    }
    2.0 / denom
}

/// Compute the post-shock **sawtooth (Fay)** harmonic spectrum for harmonics
/// n = 1..=n_max at parameter σ (index 0 ↔ n = 1).
#[must_use]
pub fn sawtooth_harmonic_spectrum(n_max: u32, sigma: f64) -> Vec<f64> {
    (1..=n_max)
        .map(|n| sawtooth_harmonic_amplitude(n, sigma))
        .collect()
}
