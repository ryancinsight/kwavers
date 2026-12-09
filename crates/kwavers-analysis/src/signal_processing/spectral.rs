//! Welch's method: averaged-periodogram power spectral density.
//!
//! A general signal-processing utility, not tied to one modality. Doppler flow
//! analysis uses it on slow-time ensembles; quantitative-ultrasound tissue
//! characterization uses it on gated RF.
//!
//! ## Mathematical Foundation
//!
//! **Welch's Averaged Modified Periodogram** (Welch 1967):
//!
//! Given N real samples `x`N`` with sampling frequency `f_s`:
//!
//! 1. Divide into K overlapping segments of length M with step `hop = M·(1−overlap)`:
//!    `x_j`N` = x[j·hop + n]`, `n = 0,…,M−1`
//!
//! 2. Apply Hann window `w`N` = ½·(1 − cos(2π n/(M−1)))`:
//!    `ỹ_j`N` = x_j`N`·w`N``
//!
//! 3. Compute windowed periodogram for segment j:
//!    ```text
//!    P_j`K` = (1 / (f_s · M · U)) · |FFT(ỹ_j)`K`|²
//!    ```
//!    where `U = (1/M) Σ w`N`²` is the normalisation factor for window power.
//!
//! 4. Average over all K segments:
//!    ```text
//!    PSD`K` = (1/K) Σ_j P_j`K`,    k = 0,…,M/2
//!    ```
//!
//! The result is the one-sided PSD in units of [signal_unit²/Hz].
//! Frequency resolution: `Δf = f_s / M`; maximum frequency: `f_max = f_s / 2`.
//!
//! ## Hann Window Properties
//!
//! Hann (von Hann) window provides:
//! - Main-lobe width: 8·Δf (moderate frequency resolution)
//! - First side-lobe level: −31.5 dB (good leakage rejection)
//! - Window normalisation: `U = 3/8` (energy correction factor)
//!
//! ## References
//! - Welch PD (1967). "The use of fast Fourier transform for the estimation of power
//!   spectra: a method based on time averaging over short, modified periodograms."
//!   *IEEE Trans Audio Electroacoust* 15(2):70–73. DOI:10.1109/TAU.1967.1161901
//! - Harris FJ (1978). "On the use of windows for harmonic analysis with the discrete
//!   Fourier transform." *Proc IEEE* 66(1):51–83.
//! - Evans DH, McDicken WN (2000). *Doppler Ultrasound: Physics, Instrumentation and
//!   Signal Processing* (2nd ed.). Wiley.

use apollo::{fft_1d_array, Complex64};
use eunomia::FloatElement;
use kwavers_core::constants::numerical::TWO_PI;
use kwavers_core::error::{KwaversError, KwaversResult};
use leto::{Array1, ArrayView1};

/// Spectral analysis configuration
#[derive(Debug, Clone)]
pub struct SpectralConfig {
    /// FFT segment length M (should be a power of 2 for efficiency)
    pub fft_size: usize,
    /// Fractional overlap between segments (0.0 = no overlap, 0.75 = 75% overlap)
    pub overlap: f64,
}

impl Default for SpectralConfig {
    fn default() -> Self {
        Self {
            fft_size: 256,
            overlap: 0.75,
        }
    }
}

/// Spectral analysis processor using Welch's averaged periodogram method
#[derive(Debug, Clone)]
pub struct SpectralAnalysis {
    config: SpectralConfig,
}

impl SpectralAnalysis {
    #[must_use]
    pub fn new(config: SpectralConfig) -> Self {
        Self { config }
    }

    /// Compute one-sided power spectral density via Welch's averaged periodogram.
    ///
    /// # Algorithm
    ///
    /// 1. Build a Hann window (rectangular for two samples) of length `config.fft_size`
    /// 2. Use overlapping full-length segments, ignoring any partial tail
    /// 3. Window each segment; compute periodogram via FFT
    /// 4. Average periodograms and apply frequency normalisation
    ///
    /// # Arguments
    /// * `signal`      – Real-valued time-domain samples (any length ≥ 1)
    /// * `sample_rate` – Sampling frequency (Hz); used for PSD normalisation to [unit²/Hz]
    ///
    /// # Returns
    /// One-sided PSD of length `fft_size/2 + 1`, from DC to the highest nonnegative FFT bin.
    /// If `signal.len() < fft_size`, the signal is zero-padded to one segment.
    ///
    /// # Errors
    /// Returns `InvalidInput` if `fft_size < 2` or `sample_rate ≤ 0`.
    pub fn compute_psd(
        &self,
        signal: ArrayView1<f64>,
        sample_rate: f64,
    ) -> KwaversResult<Array1<f64>> {
        let m = self.config.fft_size;

        if m < 2 {
            return Err(KwaversError::InvalidInput(
                "fft_size must be ≥ 2".to_owned(),
            ));
        }
        if sample_rate <= 0.0 {
            return Err(KwaversError::InvalidInput(
                "sample_rate must be positive".to_owned(),
            ));
        }

        let n_signal = signal.size();
        let out_len = m / 2 + 1; // one-sided spectrum length
        let mut psd_sum = Array1::<f64>::zeros([out_len]);
        if n_signal == 0 {
            return Ok(psd_sum);
        }

        // ── Hann window ────────────────────────────────────────────────────────
        // w[n] = ½·(1 − cos(2πn/(M−1)))   for n = 0,…,M−1
        let window: Array1<f64> = Array1::from_shape_fn([m], |idx| {
            let n = idx[0];
            if m == 2 {
                // A two-point symmetric Hann is all zeros.
                1.0
            } else {
                0.5 * (1.0 - (TWO_PI * f64::from_count(n) / f64::from_count(m - 1)).cos())
            }
        });

        // Window power normalisation factor: U = (1/M) Σ w[n]²
        // For Hann window U = 3/8 analytically; compute numerically for generality.
        let u_norm: f64 = window.iter().map(|&w| w * w).sum::<f64>() / f64::from_count(m);

        // Normalisation divisor: f_s · M · U
        let psd_scale = sample_rate * f64::from_count(m) * u_norm;

        // ── Segment and average ────────────────────────────────────────────────
        let hop =
            ((m as f64 * (1.0 - self.config.overlap.clamp(0.0, 0.99))).round() as usize).max(1);

        let mut windowed = Array1::<f64>::zeros([m]);
        let mut n_segments = 0usize;
        let last_start = n_signal.saturating_sub(m);
        for start in (0..=last_start).step_by(hop) {
            // For a short record there is exactly one start, so the unwritten
            // part of the zero-initialised buffer remains padding.
            let segment_len = (n_signal - start).min(m);
            for i in 0..segment_len {
                windowed[i] = signal[start + i] * window[i];
            }

            let spectrum: Array1<Complex64> = fft_1d_array(&windowed);
            for k in 0..out_len {
                let power = spectrum[k].norm_sqr();
                let is_nyquist = m.is_multiple_of(2) && k == m / 2;
                let scale = if k == 0 || is_nyquist { 1.0 } else { 2.0 };
                psd_sum[k] += scale * power / psd_scale;
            }
            n_segments += 1;
        }

        // Average over all segments
        Ok(psd_sum.mapv(|x| x / f64::from_count(n_segments)))
    }

    /// Frequency axis for the PSD output (Hz).
    ///
    /// Returns `fft_size/2 + 1` frequencies from DC to the highest nonnegative FFT bin.
    #[must_use]
    pub fn frequency_axis(&self, sample_rate: f64) -> Array1<f64> {
        let out_len = self.config.fft_size / 2 + 1;
        Array1::from_shape_fn([out_len], |idx| {
            let k = idx[0];
            f64::from_count(k) * sample_rate / f64::from_count(self.config.fft_size)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    /// **Test: PSD of a pure tone peaks at the correct frequency bin**
    ///
    /// Signal: `x`N` = sin(2π f₀ n / f_s)`, expected peak at bin `k = f₀ / Δf`.
    /// Verification: peak bin index equals `round(f₀ × fft_size / f_s)`.
    /// # Panics
    /// - Panics if an internal invariant assumed to hold at this call site is violated.
    ///
    #[test]
    fn test_psd_pure_tone_peak_at_correct_frequency() {
        let config = SpectralConfig {
            fft_size: 256,
            overlap: 0.5,
        };
        let spectral = SpectralAnalysis::new(config);

        let sample_rate = 10_000.0_f64; // 10 kHz
        let f0 = 1_000.0_f64; // 1 kHz tone — exactly at bin k=25 for fft_size=256, fs=10kHz
        let n_samples = 1024usize;

        let signal: Array1<f64> = Array1::from_shape_fn([n_samples], |idx_n| {
            let n = idx_n[0];
            (2.0 * PI * f0 * f64::from_count(n) / sample_rate).sin()
        });

        let psd = spectral.compute_psd(signal.view(), sample_rate).unwrap();

        // Expected peak bin: k = f₀ × fft_size / f_s = 1000 × 256 / 10000 = 25
        let expected_bin = (f0 * 256.0 / sample_rate).round() as usize;
        let peak_bin = psd
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap();

        assert_eq!(
            peak_bin, expected_bin,
            "PSD peak at bin {peak_bin}, expected bin {expected_bin} (f₀={f0} Hz)"
        );
    }

    /// **Test: PSD of zero signal is all-zero**
    /// # Panics
    /// - Panics if an internal invariant assumed to hold at this call site is violated.
    ///
    #[test]
    fn test_psd_zero_signal() {
        let spectral = SpectralAnalysis::new(SpectralConfig::default());
        let signal = Array1::<f64>::zeros([512]);
        let psd = spectral.compute_psd(signal.view(), 8000.0).unwrap();
        assert!(
            psd.iter().all(|&v| v == 0.0),
            "PSD of zero signal should be all-zero"
        );
    }

    /// **Test: PSD is non-negative for all frequencies**
    ///
    /// Physical constraint: power spectral density must be ≥ 0 everywhere.
    /// # Panics
    /// - Panics if an internal invariant assumed to hold at this call site is violated.
    ///
    #[test]
    fn test_psd_non_negative() {
        let spectral = SpectralAnalysis::new(SpectralConfig::default());
        let sample_rate = 44100.0_f64;
        // White-noise-like signal: sum of two incommensurate frequencies
        let signal: Array1<f64> = Array1::from_shape_fn([2048], |idx_n| {
            let n = idx_n[0];
            (2.0 * PI * 1234.5 * f64::from_count(n) / sample_rate).sin()
                + 0.5 * (2.0 * PI * 5678.9 * f64::from_count(n) / sample_rate).sin()
        });
        let psd = spectral.compute_psd(signal.view(), sample_rate).unwrap();
        for (k, &v) in psd.iter().enumerate() {
            assert!(v >= 0.0, "PSD[{k}] = {v} < 0 (must be non-negative)");
        }
    }

    /// **Test: frequency axis has correct length and endpoint**
    /// # Panics
    /// - Panics if an internal precondition is violated.
    ///
    #[test]
    fn test_frequency_axis_length_and_nyquist() {
        let config = SpectralConfig {
            fft_size: 256,
            overlap: 0.5,
        };
        let spectral = SpectralAnalysis::new(config);
        let fs = 10_000.0_f64;
        let freq = spectral.frequency_axis(fs);

        assert_eq!(freq.size(), 129); // fft_size/2 + 1 = 129
        assert!((freq[0]).abs() < 1e-10); // DC = 0
        assert!(
            (freq[128] - fs / 2.0).abs() < 1e-6,
            "Nyquist = {}",
            freq[128]
        ); // Nyquist = 5000 Hz
    }

    /// **Test: PSD integral approximates signal power (Parseval's theorem)**
    ///
    /// For a single full segment (N = fft_size) with no overlap:
    /// `∫ PSD df ≈ mean(x²)`. The equality holds because `compute_psd`
    /// normalises each periodogram by the window power `U = (1/M) Σ w²`
    /// (3/8 for Hann), so the window's power loss is divided back out
    /// rather than appearing in the integral; the residual discrepancy
    /// is spectral leakage of the finite segment, which the wide
    /// acceptance band below covers.
    /// # Panics
    /// - Panics if an internal invariant assumed to hold at this call site is violated.
    ///
    #[test]
    fn test_psd_parseval_consistency() {
        let m = 512usize;
        let config = SpectralConfig {
            fft_size: m,
            overlap: 0.0,
        };
        let spectral = SpectralAnalysis::new(config);
        let fs = 16_000.0_f64;
        let f0 = 2_000.0_f64;

        let signal: Array1<f64> = Array1::from_shape_fn([m], |idx| {
            let n = idx[0];
            (2.0 * PI * f0 * f64::from_count(n) / fs).sin()
        });

        let signal_power = signal.iter().map(|&x| x * x).sum::<f64>() / f64::from_count(m);
        let psd = spectral.compute_psd(signal.view(), fs).unwrap();

        // Numerical integral: Σ PSD[k] × Δf   (Δf = fs/m)
        let df = fs / f64::from_count(m);
        let integrated_power: f64 = psd.iter().sum::<f64>() * df;

        // The integrated power should be within a factor of 2 of the signal power.
        // The Hann window's 3/8 power factor is already divided out by the
        // `U` normalisation in `compute_psd`, so the band only has to cover
        // spectral leakage of the finite segment.
        assert!(
            integrated_power > signal_power * 0.3 && integrated_power < signal_power * 2.0,
            "Integrated PSD power {integrated_power:.4} vs signal power {signal_power:.4} — should be comparable"
        );
    }
    #[test]
    fn overlap_does_not_add_partial_windows_to_a_single_full_record() {
        let one_window = Array1::from_shape_fn([8], |idx| f64::from_count(idx[0]) + 1.0);
        let with_tail = Array1::from_shape_fn([9], |idx| f64::from_count(idx[0]) + 1.0);
        let reference = SpectralAnalysis::new(SpectralConfig {
            fft_size: 8,
            overlap: 0.0,
        });
        let overlapping = SpectralAnalysis::new(SpectralConfig {
            fft_size: 8,
            overlap: 0.75,
        });

        let expected = reference.compute_psd(one_window.view(), 8.0).unwrap();
        for signal in [&one_window, &with_tail] {
            let actual = overlapping.compute_psd(signal.view(), 8.0).unwrap();
            assert!(actual
                .iter()
                .zip(expected.iter())
                .all(|(a, b)| (a - b).abs() < 1.0e-12));
        }
    }

    #[test]
    fn odd_fft_includes_the_negative_frequency_partner_of_the_top_bin() {
        let spectral = SpectralAnalysis::new(SpectralConfig {
            fft_size: 5,
            overlap: 0.0,
        });
        let impulse = Array1::from_shape_fn([5], |idx| if idx[0] == 2 { 1.0 } else { 0.0 });
        let psd = spectral.compute_psd(impulse.view(), 5.0).unwrap();
        // The centre Hann weight is 1; the squared weights sum to 1.5.
        assert!((psd.iter().sum::<f64>() - 2.0 / 3.0).abs() < 1.0e-12);
    }
}
