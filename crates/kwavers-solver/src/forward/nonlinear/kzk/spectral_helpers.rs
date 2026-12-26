//! Shared spectral-index helpers for the KZK diffraction and absorption
//! operators.
//!
//! All FFT-based diffraction operators need to convert a linear array index
//! into a signed wavenumber that accounts for FFT ordering (positive
//! frequencies first, then negative frequencies in wrap-around order).
//! This module provides a single zero-cast implementation used across every
//! diffraction variant to avoid repeating the same pattern.
//!
//! # Sign convention
//!
//! This module uses the **physics convention**: the Nyquist bin at index `n/2`
//! maps to the **positive** Nyquist frequency `+π/Δx`. This differs from
//! `apollo::fftfreq` (and NumPy's `fftfreq`) which map `n/2` to the negative
//! Nyquist frequency `−π/Δx` for even-length arrays. Use this module
//! (not `Grid::compute_kx/ky/kz`) wherever the positive-Nyquist convention
//! is required by the solver's mathematical derivation.

use kwavers_core::constants::numerical::TWO_PI;

/// Convert FFT-ordered index `i` and array size `n` into the corresponding
/// signed spatial frequency index.
///
/// FFT output convention:
/// - indices `0..=(n/2)` hold zero and positive frequencies
/// - indices `(n/2+1)..(n)` hold negative frequencies in wrap-around order
///
/// Returns the signed integer displacement from zero frequency:
///   `i as isize` for `i <= n/2`
///   `(i as isize - n as isize)` for `i > n/2`
#[inline(always)]
fn signed_spectral_index(i: usize, n: usize) -> isize {
    if i <= n / 2 {
        i as isize
    } else {
        i as isize - n as isize
    }
}

/// Compute the signed wavenumber (rad/m) for FFT-ordered index `i` in a grid
/// of size `n` with physical spacing `d` (m).
///
/// `dk = 2π / (n * d)` and the signed index is computed via the
/// crate-private `signed_spectral_index` helper to avoid double `as f64`
/// casts in hot loops.
///
/// # Example
///
/// ```
/// # use kwavers_solver::forward::nonlinear::kzk::spectral_helpers::fft_wavenumber;
/// let kx = fft_wavenumber(0, 128, 1e-4);  // zero frequency
/// assert_eq!(kx, 0.0);
/// let kx = fft_wavenumber(64, 128, 1e-4); // Nyquist
/// assert!(kx > 0.0);
/// ```
#[inline(always)]
pub fn fft_wavenumber(i: usize, n: usize, d: f64) -> f64 {
    let dk = TWO_PI / (n as f64 * d);
    signed_spectral_index(i, n) as f64 * dk
}

/// Build a 1-D vector of signed wavenumbers for a grid of size `n` and
/// physical spacing `d`.
///
/// Delegates to [`kwavers_math::fft::wavenumber_vec_positive_nyquist`]
/// which is the cross-crate SSOT for the positive-at-Nyquist convention.
#[inline]
#[must_use]
pub fn wavenumber_vec(n: usize, d: f64) -> Vec<f64> {
    kwavers_math::fft::wavenumber_vec_positive_nyquist(n, d)
}

/// Folded non-negative angular frequency for temporal FFT-ordered index `k`
/// in a grid of `nt` samples with time step `dt`.
///
/// The positive-frequency fold means `ω(nt - k) = ω(k)` for `k > nt/2`.
/// This is the value used by broadband and Padé diffraction operators for the
/// per-harmonic exact propagator.
#[inline(always)]
pub fn folded_omega(k: usize, nt: usize, dt: f64) -> f64 {
    let domega = TWO_PI / (nt as f64 * dt);
    folded_bin(k, nt) as f64 * domega
}

/// Positive-frequency fold of temporal FFT-ordered index `k`: `k` for
/// `k ≤ nt/2`, else `nt − k`. The Nyquist bin of an even `nt` folds to
/// itself, so it is treated as the positive frequency `f_s/2`.
#[inline(always)]
const fn folded_bin(k: usize, nt: usize) -> usize {
    if k <= nt / 2 {
        k
    } else {
        nt - k
    }
}

/// Folded non-negative frequency (Hz) of temporal FFT-ordered index `k`:
/// `f_k = fold(k) / (nt·dt)`, the cyclic-frequency twin of [`folded_omega`].
#[inline(always)]
#[must_use]
pub fn folded_frequency_hz(k: usize, nt: usize, dt: f64) -> f64 {
    let df = 1.0 / (nt as f64 * dt);
    folded_bin(k, nt) as f64 * df
}

/// Power-law absorption rate `α(f_k) = alpha0_np·f_k^power` (Np/m) of every
/// retarded-time FFT bin, `f_k` from [`folded_frequency_hz`].
///
/// The DC bin is `0` (no loss at zero frequency, and no `0^y` evaluation for
/// `y ≤ 0`). Negative-frequency bins share their positive twin's rate, so a
/// mask built from the rates keeps a real waveform real. This is the single
/// per-bin owner behind the KZK and cylindrical-KZK forward masks and the
/// backward compensation gain (Szabo 1994, J. Acoust. Soc. Am. 96(1),
/// 491–500, eq. 2).
#[must_use]
pub fn power_law_bin_rates(alpha0_np: f64, power: f64, nt: usize, dt: f64) -> Vec<f64> {
    (0..nt)
        .map(|k| {
            if k == 0 {
                0.0
            } else {
                alpha0_np * folded_frequency_hz(k, nt, dt).powf(power)
            }
        })
        .collect()
}

/// Exact absorption sub-step mask `exp(−rate_k·step_length)` for per-bin
/// rates from [`power_law_bin_rates`] (Np/m) over `step_length` (m).
#[must_use]
pub fn attenuation_mask(rates: &[f64], step_length: f64) -> Vec<f64> {
    rates
        .iter()
        .map(|&rate| (-rate * step_length).exp())
        .collect()
}

#[cfg(test)]
mod tests;
