//! Backward-march (time-reversal) absorption policy for the KZK absorption
//! sub-step (#1841).
//!
//! # Problem
//!
//! A forward march attenuates each retarded-time frequency bin by
//! `exp(−α(f)·Δz)` per sub-step. Marching backward with the same attenuation
//! (the adjoint of the forward operator) weakens a back-propagated source by
//! a further `exp(−α(f)·L)` instead of undoing the forward loss. The exact
//! inverse is the gain `exp(+α(f)·|Δz|)`, but with `α ∝ f^y` that gain is
//! unbounded at high frequency, so noise near the retarded-time Nyquist bin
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
//! ```
//!
//! **Theorem (gain cap).** For `f ≤ f_c`, `W(f) ≤ 1` and `α(f) ≤ α(f_c)`; for
//! `f > f_c`, `s(f) ≤ 0`. Hence every bin's cumulative gain over a march of
//! length `L` is at most `exp(α(f_c)·L)`. With the cutoff chosen from a
//! maximum gain `G_max` (dB) over the whole axial grid `L = nz·dz`,
//! `α₀·f_c^y·L = G_max·ln(10)/20`, so no bin is ever amplified by more than
//! `G_max`. Inside the flat band (`f ≤ (1 − r)·f_c`) the gain is the exact
//! inverse `exp(+α(f)·|Δz|)`. ∎
//!
//! The Tukey taper avoids the Gibbs ringing a hard spectral cut would add to
//! the retarded-time waveform.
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

use kwavers_core::constants::DB_TO_NP;
use kwavers_signal::{apodization_value, SignalWindowType};

use super::spectral_helpers::folded_frequency_hz;

/// How the KZK absorption sub-step acts during a backward (time-reversal)
/// axial march (`PropagationDirection::Backward`, negative step).
///
/// Forward marches always attenuate by `exp(−α(f)·Δz)`; this policy only
/// changes backward sub-steps.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BackwardAbsorption {
    /// Attenuate by `exp(−α(f)·|Δz|)` exactly as going forward: the adjoint of
    /// the forward absorption operator (behaviour before #1841). A source
    /// back-propagated this way comes out weaker by `exp(−α(f)·L)`.
    Attenuate,
    /// Undo the forward absorption with the band-limited inverse gain
    /// described in [`AbsorptionCompensation`] (default).
    Compensate(AbsorptionCompensation),
}

impl Default for BackwardAbsorption {
    fn default() -> Self {
        Self::Compensate(AbsorptionCompensation::default())
    }
}

/// Band limit of the backward absorption compensation.
///
/// Defaults: cutoff from a 40 dB maximum gain over the axial grid, Tukey taper
/// ratio 0.5, bins above the cutoff left lossless ([`BeyondBand::Unity`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AbsorptionCompensation {
    /// Where the compensation band ends.
    pub cutoff: CompensationCutoff,
    /// Tukey cosine fraction `r ∈ [0, 1]` of the symmetric window over
    /// `[−f_c, f_c]`: the gain is exact up to `(1 − r)·f_c` and tapers to no
    /// compensation at `f_c`. `0` is a hard cut, `1` a Hann taper.
    pub taper_ratio: f64,
    /// Treatment of bins at and above the cutoff.
    pub beyond_band: BeyondBand,
}

impl AbsorptionCompensation {
    /// Default maximum cumulative gain over the axial grid, in dB.
    ///
    /// The compensation amplifies noise at frequency `f` by the same factor
    /// it restores the signal, so the cap is the usable dynamic range: noise
    /// 40 dB below the signal peak can at most reach the peak level.
    pub const DEFAULT_MAX_GAIN_DB: f64 = 40.0;
    /// Default Tukey taper ratio (k-Wave `getAlphaFilter` default).
    pub const DEFAULT_TAPER_RATIO: f64 = 0.5;

    /// Resolve the cutoff frequency `f_c` (Hz) for a power law
    /// `α(f) = alpha0_np·f^power` (Np/m) over a march of `path_length` (m).
    ///
    /// Returns `f64::INFINITY` (no band limit needed) when the medium is
    /// lossless or the path is empty.
    #[must_use]
    pub fn cutoff_hz(&self, alpha0_np: f64, power: f64, path_length: f64) -> f64 {
        match self.cutoff {
            CompensationCutoff::FrequencyHz(frequency) => frequency,
            CompensationCutoff::MaxGainDb(gain_db) => {
                let rate = alpha0_np * path_length;
                if rate > 0.0 && power > 0.0 {
                    (gain_db * DB_TO_NP / rate).powf(power.recip())
                } else {
                    f64::INFINITY
                }
            }
        }
    }

    /// Signed absorption weight `s(f)` at `frequency` for cutoff `cutoff_hz`:
    /// the backward sub-step gain is `exp(+s(f)·α(f)·|Δz|)`.
    #[must_use]
    pub fn weight(&self, frequency: f64, cutoff_hz: f64) -> f64 {
        // Upper half of the symmetric Tukey window over [−f_c, f_c]; zero at
        // and beyond f_c (shared FBP-apodization SSOT over `leto_ops::tukey`).
        let window = apodization_value(
            SignalWindowType::Tukey {
                alpha: self.taper_ratio,
            },
            frequency / cutoff_hz,
        );
        match self.beyond_band {
            BeyondBand::Unity => window,
            BeyondBand::Attenuate => window.mul_add(2.0, -1.0),
        }
    }

    /// Check that the band parameters are finite and in range.
    ///
    /// # Errors
    ///
    /// Returns a message when the taper ratio lies outside `[0, 1]` or the
    /// cutoff frequency / maximum gain is not finite and positive.
    pub fn validate(&self) -> Result<(), String> {
        if !(0.0..=1.0).contains(&self.taper_ratio) {
            return Err(format!(
                "Absorption compensation taper ratio must lie in [0, 1], got {}",
                self.taper_ratio
            ));
        }
        let (value, label) = match self.cutoff {
            CompensationCutoff::FrequencyHz(frequency) => (frequency, "cutoff frequency"),
            CompensationCutoff::MaxGainDb(gain_db) => (gain_db, "maximum gain"),
        };
        if !(value.is_finite() && value > 0.0) {
            return Err(format!(
                "Absorption compensation {label} must be finite and positive, got {value}"
            ));
        }
        Ok(())
    }
}

impl Default for AbsorptionCompensation {
    fn default() -> Self {
        Self {
            cutoff: CompensationCutoff::MaxGainDb(Self::DEFAULT_MAX_GAIN_DB),
            taper_ratio: Self::DEFAULT_TAPER_RATIO,
            beyond_band: BeyondBand::Unity,
        }
    }
}

/// How the compensation cutoff `f_c` is chosen.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CompensationCutoff {
    /// `f_c` where the cumulative inverse gain over the whole axial grid
    /// (`nz·dz`) reaches this many dB: `α(f_c)·nz·dz = G·ln(10)/20`. Set it to
    /// the data's signal-to-noise ratio (Treeby et al. 2010, §3).
    MaxGainDb(f64),
    /// Explicit cutoff frequency in Hz, e.g. the upper edge of the source or
    /// receiver bandwidth.
    FrequencyHz(f64),
}

/// Treatment of retarded-time bins at and above the compensation cutoff.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BeyondBand {
    /// No gain and no loss above `f_c` (k-Wave `alpha_filter`): the window
    /// scales the compensating absorption to zero.
    Unity,
    /// Keep the forward-style loss `exp(−α(f)·|Δz|)` above `f_c`, tapering
    /// from full gain to full loss across the window's taper.
    Attenuate,
}

/// Pre-computed backward sub-step gains (one entry per retarded-time bin).
#[derive(Debug, Clone)]
pub(super) struct BackwardGain {
    /// Signed log-gain rate `s(f_k)·α(f_k)` in Np/m.
    rate: Vec<f64>,
    /// `exp(rate·dz/2)`, the Strang half step.
    pub(super) half: Vec<f64>,
    /// `exp(rate·dz)`, the full step.
    pub(super) full: Vec<f64>,
    /// Resolved cutoff frequency (Hz).
    pub(super) cutoff_hz: f64,
}

impl BackwardGain {
    /// Build the gains from the per-bin forward rates `α(f_k)`
    /// ([`power_law_bin_rates`](super::spectral_helpers::power_law_bin_rates) for `α(f) = alpha0_np·f^power`, bin spacing
    /// `1/(nt·dt)` with `nt = rates.len()`) over a grid of `nz` steps of `dz`.
    pub(super) fn new(
        compensation: &AbsorptionCompensation,
        rates: &[f64],
        alpha0_np: f64,
        power: f64,
        dt: f64,
        dz: f64,
        nz: usize,
    ) -> Self {
        let cutoff_hz = compensation.cutoff_hz(alpha0_np, power, nz as f64 * dz);
        let nt = rates.len();
        let rate: Vec<f64> = rates
            .iter()
            .enumerate()
            .map(|(k, &alpha)| {
                compensation.weight(folded_frequency_hz(k, nt, dt), cutoff_hz) * alpha
            })
            .collect();
        let half = Self::mask(&rate, 0.5 * dz);
        let full = Self::mask(&rate, dz);
        Self {
            rate,
            half,
            full,
            cutoff_hz,
        }
    }

    /// Gain mask `exp(rate·step_length)` for an arbitrary step length.
    pub(super) fn exact(&self, step_length: f64) -> Vec<f64> {
        Self::mask(&self.rate, step_length)
    }

    fn mask(rate: &[f64], step_length: f64) -> Vec<f64> {
        rate.iter().map(|&r| (r * step_length).exp()).collect()
    }
}

#[cfg(test)]
mod tests;
