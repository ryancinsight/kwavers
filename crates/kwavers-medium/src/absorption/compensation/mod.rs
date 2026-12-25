//! Backward-march (time-reversal) absorption compensation for power-law
//! media (#1841).
//!
//! Solver-neutral: the policy, cutoff and window below depend only on the
//! power law `α(f) = α₀·f^y`, a march length and a frequency, so any
//! backward march (the KZK retarded-time march re-exports them from
//! `kwavers_solver::forward::nonlinear::kzk`) can use them.
//!
//! # Problem
//!
//! A forward march attenuates each frequency bin by
//! `exp(−α(f)·Δz)` per sub-step. Marching backward with the same attenuation
//! (the adjoint of the forward operator) weakens a back-propagated source by
//! a further `exp(−α(f)·L)` instead of undoing the forward loss. The exact
//! inverse is the gain `exp(+α(f)·|Δz|)`, but with `α ∝ f^y` that gain is
//! unbounded at high frequency, so noise near the Nyquist bin
//! grows by `exp(+α(f_Nyq)·L)` over a long path.
//!
//! # Band-limited compensation (default for backward marches)
//!
//! Following the regularised time-reversal absorption compensation of
//! Treeby, Zhang & Cox (2010), the compensating absorption operator is
//! multiplied by a smooth Tukey window `W(f)` that is 1 in the usable band
//! and tapers to 0 at a cutoff `f_c` (k-Wave's `medium.alpha_filter` built by
//! `getAlphaFilter`, applied with `medium.alpha_sign` reversed). Per sub-step
//! of length `|Δz|` the bin gain is
//!
//! ```text
//! G(f) = exp(+s(f) · α(f) · |Δz|)
//! s(f) = W(f)            beyond-band Unity      (k-Wave: lossless above f_c)
//! s(f) = 2·W(f) − 1      beyond-band Attenuate  (gain in band, loss above f_c)
//! s(f) = W(f)            beyond-band Zero       (and × W(f)^(|Δz|/L): the
//!                                               low-pass W once per march)
//! ```
//!
//! **Theorem (gain cap).** For `f ≤ f_c`, `W(f) ≤ 1` and `α(f) ≤ α(f_c)`; for
//! `f > f_c`, `s(f) ≤ 0`; the `Zero` low-pass factor is at most 1. Hence every bin's cumulative gain over a march of
//! length `L` is at most `exp(α(f_c)·L)`. With the cutoff chosen from a
//! maximum gain `G_max` (dB) over the march length `L` (the KZK axial grid
//! `nz·dz`), `α₀·f_c^y·L = G_max·ln(10)/20`, so no bin is ever amplified by
//! more than `G_max`. Inside the flat band (`f ≤ (1 − r)·f_c`) the gain is the
//! exact inverse `exp(+α(f)·|Δz|)`. ∎
//!
//! The argument needs `α` nondecreasing in `f` (`y > 0`); for `y ≤ 0` the
//! per-bin rate is additionally clamped at `G_max·ln(10)/20 / L`
//! ([`AbsorptionCompensation::rate`]), so the cap holds for any exponent.
//! It is a cap per march of length `L`: marching further compounds it.
//!
//! The Tukey taper avoids the Gibbs ringing a hard spectral cut would add to
//! the time waveform.
//!
//! # References
//!
//! - Treeby BE, Zhang EZ, Cox BT (2010). "Photoacoustic tomography in
//!   absorbing acoustic media using time reversal." Inverse Problems 26(11),
//!   115003, §3 (filtered absorption compensation, Tukey window, cutoff from
//!   the noise floor). DOI: 10.1088/0266-5611/26/11/115003
//! - Treeby BE, Cox BT (2010). "k-Wave: MATLAB toolbox for the simulation and
//!   reconstruction of photoacoustic wave fields." J. Biomed. Opt. 15(2),
//!   021314; k-Wave `getAlphaFilter.m` (Tukey taper ratio default 0.5).
//! - Harris FJ (1978). Proc. IEEE 66(1), 51–83 (Tukey window).

mod band;
mod policy;

pub use band::{AbsorptionCompensation, BeyondBand, CompensationCutoff};
pub use policy::BackwardAbsorption;

#[cfg(test)]
mod tests;
