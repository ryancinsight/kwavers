//! Harmonic amplitudes of an initially sinusoidal, lossless plane wave:
//! the pre-shock Fubini series and the far-field Fay sawtooth asymptote.

use kwavers_math::jn;

#[cfg(test)]
mod tests;

/// Evaluate the normalised amplitude of the nth harmonic at nonlinear parameter σ.
///
/// Fubini (1935) showed that for a lossless plane wave in the pre-shock
/// regime (σ < 1):
/// ```text
/// Bₙ(σ) = 2/(n·σ) · Jₙ(n·σ)
/// ```
/// where Jₙ is the Bessel function of the first kind of order n.
///
/// # Arguments
/// * `n` – harmonic number (n ≥ 1)
/// * `sigma` – Fubini–Euler parameter (0 ≤ σ < 1)
///
/// # Reference
/// Hamilton & Blackstock (1998) *Nonlinear Acoustics*, §3.3.
#[must_use]
pub fn fubini_harmonic_amplitude(n: u32, sigma: f64) -> f64 {
    let n_f = f64::from(n);
    let x = n_f * sigma;
    if x.abs() < 1e-15 {
        return if n == 1 { 1.0 } else { 0.0 };
    }
    2.0 / x * jn(n as usize, x)
}

/// Compute the Fubini harmonic spectrum for harmonics n = 1..=n_max at parameter σ.
///
/// Returns a `Vec<f64>` of length `n_max` where index 0 corresponds to n = 1.
#[must_use]
pub fn fubini_harmonic_spectrum(n_max: u32, sigma: f64) -> Vec<f64> {
    (1..=n_max)
        .map(|n| fubini_harmonic_amplitude(n, sigma))
        .collect()
}

/// Normalised amplitude of the nth harmonic in the **post-shock sawtooth (Fay)
/// region**, the complement of the pre-shock [`fubini_harmonic_amplitude`].
///
/// Past shock formation (σ ≥ 1) the lossless plane wave becomes a sawtooth whose
/// slope — and hence amplitude — decays as `1/(1+σ)` (energy lost at the shock).
/// The Fourier series of that sawtooth gives
/// ```text
/// Bₙ(σ) = 2 / (n·(1+σ))     (σ ≥ 1)
/// ```
/// so every harmonic decays as `1/n` (the sawtooth signature) and the whole
/// spectrum decays as `1/(1+σ)` with distance. Together with the Fubini solution
/// this is the Fay–Fubini pair connected by Blackstock (1966).
///
/// # Arguments
/// * `n` – harmonic number (n ≥ 1; `n = 0` returns 0)
/// * `sigma` – normalised distance σ = z/z_s (sawtooth region σ ≥ 1)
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
