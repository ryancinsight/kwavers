//! Band limit, Tukey taper and beyond-band treatment of the backward
//! absorption compensation (Treeby, Zhang & Cox 2010, §3; k-Wave
//! `getAlphaFilter`).

use kwavers_core::constants::DB_TO_NP;
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_signal::{apodization_value, SignalWindowType};

/// Band limit of the backward absorption compensation.
///
/// Defaults: cutoff from a 40 dB maximum gain over the march length, Tukey taper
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
    /// Default maximum cumulative gain over the march length, in dB.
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

    /// Upper half of the symmetric Tukey window `W(f)` over `[−f_c, f_c]`:
    /// 1 in the flat band, tapering to 0 at `f_c`, and 0 at and beyond `f_c`
    /// (shared FBP-apodization SSOT over `leto_ops::tukey`). The explicit
    /// `f ≥ f_c` branch keeps a hard cut (`r = 0`, whose rectangular window
    /// is 1 at its edge) at zero on the cutoff bin.
    fn window(&self, frequency: f64, cutoff_hz: f64) -> f64 {
        if frequency >= cutoff_hz {
            0.0
        } else {
            apodization_value(
                SignalWindowType::Tukey {
                    alpha: self.taper_ratio,
                },
                frequency / cutoff_hz,
            )
        }
    }

    /// Signed absorption weight `s(f)` at `frequency` for cutoff `cutoff_hz`:
    /// the compensating log-gain rate is `s(f)·α(f)` before the cap and, for
    /// [`BeyondBand::Zero`], the low-pass (see [`Self::rate`]).
    #[must_use]
    pub fn weight(&self, frequency: f64, cutoff_hz: f64) -> f64 {
        let window = self.window(frequency, cutoff_hz);
        match self.beyond_band {
            BeyondBand::Unity | BeyondBand::Zero => window,
            BeyondBand::Attenuate => window.mul_add(2.0, -1.0),
        }
    }

    /// Largest log-gain rate (Np/m) a bin may receive so that its cumulative
    /// gain over one march of `path_length` (m) stays within the
    /// [`CompensationCutoff::MaxGainDb`] cap: `G·ln(10)/20 / L`. Infinite for
    /// an explicit [`CompensationCutoff::FrequencyHz`] cutoff (no dB budget)
    /// or an empty path.
    #[must_use]
    pub fn rate_cap(&self, path_length: f64) -> f64 {
        match self.cutoff {
            CompensationCutoff::MaxGainDb(gain_db) if path_length > 0.0 => {
                gain_db * DB_TO_NP / path_length
            }
            _ => f64::INFINITY,
        }
    }

    /// Log-gain rate (Np/m) of a bin at `frequency` with forward absorption
    /// `alpha` (Np/m) in a march of `path_length` (m): a backward sub-step of
    /// length `|Δz|` multiplies the bin by `exp(rate·|Δz|)`.
    ///
    /// ```text
    /// rate = min(s(f)·α(f), rate_cap)               Unity, Attenuate
    /// rate = min(W(f)·α(f), rate_cap) + ln W(f) / L  Zero
    /// ```
    ///
    /// For a nondecreasing power law (`y > 0`) the cutoff alone already holds
    /// `s(f)·α(f) ≤ α(f_c) = rate_cap`; the clamp makes the cap hold for any
    /// absorption law, including `y ≤ 0` where `α` does not grow with `f`
    /// and [`Self::cutoff_hz`] imposes no band limit. The [`BeyondBand::Zero`]
    /// term spreads the low-pass `W(f)` evenly over the march, so a whole
    /// march applies it exactly once (`-∞`, a zero mask, at and above `f_c`).
    #[must_use]
    pub fn rate(&self, frequency: f64, alpha: f64, cutoff_hz: f64, path_length: f64) -> f64 {
        let window = self.window(frequency, cutoff_hz);
        let signed = match self.beyond_band {
            BeyondBand::Unity | BeyondBand::Zero => window,
            BeyondBand::Attenuate => window.mul_add(2.0, -1.0),
        };
        let rate = (signed * alpha).min(self.rate_cap(path_length));
        if self.beyond_band == BeyondBand::Zero && window < 1.0 && path_length > 0.0 {
            rate + window.ln() / path_length
        } else {
            rate
        }
    }

    /// Check that the band parameters are finite and in range.
    ///
    /// # Errors
    ///
    /// Returns [`KwaversError::InvalidInput`] when the taper ratio lies outside `[0, 1]` or the
    /// cutoff frequency / maximum gain is not finite and positive.
    pub fn validate(&self) -> KwaversResult<()> {
        if !(0.0..=1.0).contains(&self.taper_ratio) {
            return Err(KwaversError::InvalidInput(format!(
                "Absorption compensation taper ratio must lie in [0, 1], got {}",
                self.taper_ratio
            )));
        }
        let (value, label) = match self.cutoff {
            CompensationCutoff::FrequencyHz(frequency) => (frequency, "cutoff frequency"),
            CompensationCutoff::MaxGainDb(gain_db) => (gain_db, "maximum gain"),
        };
        if !(value.is_finite() && value > 0.0) {
            return Err(KwaversError::InvalidInput(format!(
                "Absorption compensation {label} must be finite and positive, got {value}"
            )));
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
    /// `f_c` where the cumulative inverse gain over the whole march of length
    /// `L` (KZK: `nz·dz`) reaches this many dB: `α(f_c)·L = G·ln(10)/20`. Set it to
    /// the data's signal-to-noise ratio (Treeby et al. 2010, §3).
    ///
    /// The cap is a budget **per march of length `L`**: a solver that marches
    /// further (KZK: more than `nz` backward steps, e.g. repeated `solve` or
    /// `step` calls on one solver) compounds the gain, by up to `G` dB per
    /// further `L`.
    MaxGainDb(f64),
    /// Explicit cutoff frequency in Hz, e.g. the upper edge of the source or
    /// receiver bandwidth.
    FrequencyHz(f64),
}

/// Treatment of frequency bins at and above the compensation cutoff.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BeyondBand {
    /// No gain and no loss above `f_c` (k-Wave `alpha_filter`, default): the
    /// window scales the compensating absorption to zero.
    Unity,
    /// Keep the forward-style loss `exp(−α(f)·|Δz|)` above `f_c`, tapering
    /// from full gain to full loss across the window's taper.
    Attenuate,
    /// Low-pass: the in-band gain of [`BeyondBand::Unity`], and the field is
    /// additionally multiplied once per march by the Tukey window `W(f)`, so
    /// bins at and above `f_c` are removed and the taper rolls off smoothly
    /// instead of ringing like a hard cut. The window is spread over the march
    /// as `W(f)^(|Δz|/L)` per sub-step: a linear march applies exactly `W(f)`,
    /// and harmonics a nonlinear backward march generates above `f_c` are
    /// suppressed as they arise.
    Zero,
}
