//! Continuous-Wave (CW) Doppler.
//!
//! Continuous-wave Doppler insonifies with an unmodulated tone and listens on a
//! separate element. The receiver's actual sampling and decimation rates
//! limit the unambiguous spectrum. CW has no pulse repetition constraint
//! and combines scatterers along the beam without range resolution.
//!
//! # Method
//!
//! The received tone at frequency `f₀ + f_d` is quadrature-demodulated against
//! the transmit carrier `f₀`, producing a complex baseband whose instantaneous
//! frequency is the signed Doppler shift `f_d`. A short moving average attenuates
//! the `2f₀` image. The baseband spectrum (two-sided, in centred FFT order) maps
//! bin frequency to signed velocity through the Doppler equation
//!
//! ```text
//! v = f_d · c / (2 · f₀ · cos θ).
//! ```
//!
//! The sign of `f_d` encodes flow direction (toward/away), preserved by the
//! quadrature demodulation.
//!
//! # References
//! - Evans, D. H., & McDicken, W. N. (2000). *Doppler Ultrasound: Physics,
//!   Instrumentation and Signal Processing* (2nd ed.). Wiley.
//! - Jensen, J. A. (1996). *Estimation of Blood Velocities Using Ultrasound*.
//!   Cambridge University Press.

use aequitas::systems::si::quantities::{Angle, Frequency, Velocity};
use apollo::{fft_1d_complex, Complex64};
use kwavers_core::constants::fundamental::SOUND_SPEED_TISSUE;
use kwavers_core::constants::numerical::TWO_PI;
use kwavers_core::error::{KwaversError, KwaversResult};
use leto::Array1;

/// Continuous-wave Doppler configuration.
#[derive(Debug, Clone, Copy)]
pub struct CwDopplerConfig {
    /// Transmit (carrier) frequency `f₀` `Hz`.
    pub center_frequency: Frequency,
    /// Receiver sampling rate `f_s` `Hz`.
    pub sampling_rate: Frequency,
    /// Baseband (post-demodulation) analysis rate `f_bb` `Hz`.
    ///
    /// Target rate. For integer decimation use the actual rate fs / decimation below.
    /// It sets the velocity resolution (`Δv = c·f_bb/(2 f₀ N_bb)`) and the
    /// unambiguous velocity range (`±c·f_bb/(4 f₀)`). Because `f_bb` is chosen by
    /// the receiver — not tied to a pulse-repetition frequency or depth — CW
    /// Doppler avoids the pulsed-wave Nyquist limit.
    pub baseband_rate: Frequency,
    /// Speed of sound `c` [m/s].
    pub sound_speed: Velocity,
    /// Beam-to-flow angle `θ` `rad`.
    pub angle: Angle,
}

impl CwDopplerConfig {
    /// Construct with explicit parameters; `sound_speed` defaults to soft tissue
    /// and the baseband rate to 100 kHz (covers physiological velocities).
    #[must_use]
    pub fn new(center_frequency: Frequency, sampling_rate: Frequency, angle: Angle) -> Self {
        Self {
            center_frequency,
            sampling_rate,
            baseband_rate: Frequency::from_base(100e3),
            sound_speed: Velocity::from_base(SOUND_SPEED_TISSUE),
            angle,
        }
    }

    /// Decimation factor `f_s / f_bb` (≥ 1).
    #[must_use]
    pub fn decimation(&self) -> usize {
        ((self.sampling_rate.into_base() / self.baseband_rate.into_base()).round() as usize).max(1)
    }

    /// Convert a signed Doppler frequency `Hz` to a signed velocity [m/s].
    ///
    /// # Errors
    ///
    /// Returns `KwaversError::InvalidInput` when the sampling rate is not finite or not above twice
    /// the carrier, the beam angle is
    /// perpendicular to flow, or the carrier, sound speed or baseband rate is not
    /// finite and positive.
    pub fn velocity_from_frequency(&self, shift: Frequency) -> KwaversResult<Velocity> {
        Ok(self.scale()?.velocity(shift))
    }
    fn scale(&self) -> KwaversResult<super::Convention> {
        if !self.sampling_rate.into_base().is_finite()
            || self.sampling_rate.into_base() <= 2. * self.center_frequency.into_base()
        {
            return Err(KwaversError::InvalidInput(
                "CW carrier must be below RF Nyquist".into(),
            ));
        }
        super::Convention::new(
            self.center_frequency,
            self.sound_speed,
            self.angle,
            self.baseband_rate,
        )
    }
}

/// Two-sided Doppler spectrum: signed velocities and matching spectral power.
#[derive(Debug, Clone)]
pub struct CwSpectrum {
    /// Angle-corrected velocity [m/s] in ascending signed frequency order.
    pub velocity: Array1<f64>,
    /// Power at each velocity bin (|FFT|²).
    pub power: Array1<f64>,
}

impl CwSpectrum {
    /// Power-weighted mean velocity (spectral centroid).
    #[must_use]
    pub fn mean_velocity(&self) -> Velocity {
        let total: f64 = leto::sum_all(&self.power).unwrap_or(0.0);
        if total <= 0.0 {
            return Velocity::from_base(0.0);
        }
        Velocity::from_base(
            self.velocity
                .iter()
                .zip(self.power.iter())
                .map(|(&v, &p)| v * p)
                .sum::<f64>()
                / total,
        )
    }

    /// Peak (modal) velocity — the bin of maximum power.
    #[must_use]
    pub fn peak_velocity(&self) -> Velocity {
        let mut best = 0usize;
        let mut best_p = f64::NEG_INFINITY;
        for (k, &p) in self.power.iter().enumerate() {
            if p > best_p {
                best_p = p;
                best = k;
            }
        }
        Velocity::from_base(self.velocity[best])
    }
}

/// Continuous-wave Doppler processor.
#[derive(Debug, Clone, Copy)]
pub struct ContinuousWaveDoppler {
    config: CwDopplerConfig,
}

impl ContinuousWaveDoppler {
    /// Create a processor.
    #[must_use]
    pub fn new(config: CwDopplerConfig) -> Self {
        Self { config }
    }

    /// Quadrature-demodulate a real received signal to complex baseband and
    /// decimate to the configured baseband rate.
    ///
    /// Mixes with `exp(−j2π f₀ t)` (gain 2), then decimates by averaging
    /// non-overlapping blocks of `D = f_s/f_bb` samples. The block average is
    /// the anti-alias filter (first spectral null at `f_s/D = f_bb`) and also
    /// suppresses the `2f₀` image, leaving the signed Doppler baseband.
    #[must_use]
    ///
    /// # Panics
    ///
    /// Panics if a caller-supplied shape or an internal analysis state violates
    /// the precondition required by this operation.
    pub fn demodulate(&self, rf: &[f64]) -> Array1<Complex64> {
        let fs = self.config.sampling_rate.into_base();
        let f0 = self.config.center_frequency.into_base();
        let d = self.config.decimation();
        let n = rf.len();
        let n_bb = n / d;
        let mut baseband = Vec::with_capacity(n_bb.max(1));
        for m in 0..n_bb.max(1) {
            let (mut sx, mut sy) = (0.0, 0.0);
            let count = if n_bb == 0 { n } else { d };
            for k in 0..count {
                let i = m * d + k;
                if i >= n {
                    break;
                }
                let phase = TWO_PI * f0 * (i as f64) / fs;
                sx += 2.0 * rf[i] * phase.cos();
                sy += -2.0 * rf[i] * phase.sin();
            }
            let inv = 1.0 / count as f64;
            baseband.push(Complex64::new(sx * inv, sy * inv));
        }
        Array1::from_vec([baseband.len()], baseband).expect("demodulate: vec matches length")
    }

    /// Compute the two-sided Doppler velocity spectrum from a received signal.
    ///
    /// # Errors
    /// Returns `KwaversError::InvalidInput` for empty RF or invalid geometry or sampling.
    ///
    /// # Panics
    ///
    /// Panics if a caller-supplied shape or an internal analysis state violates
    /// the precondition required by this operation.
    pub fn spectrum(&self, rf: &[f64]) -> KwaversResult<CwSpectrum> {
        if rf.is_empty() {
            return Err(KwaversError::InvalidInput(
                "CW Doppler received signal is empty".to_owned(),
            ));
        }
        let scale = self.config.scale()?;
        let baseband = self.demodulate(rf);
        let n = baseband.len();
        let spectrum = fft_1d_complex(&baseband);
        // Center zero frequency for a symmetric signed-velocity axis.
        let f_bb = self.config.sampling_rate.into_base() / self.config.decimation() as f64;
        // Bin k (after shift) → baseband frequency (k − n/2)·f_bb/n.
        let half = (n / 2) as f64;
        let velocity = Array1::from_shape_fn([n], |idx| {
            let f_d = (idx[0] as f64 - half) * f_bb / n as f64;
            scale.velocity(Frequency::from_base(f_d)).into_base()
        });
        let power = Array1::from_shape_fn([n], |idx| {
            spectrum[super::Convention::fft_index(idx[0], n)].norm_sqr()
        });
        Ok(CwSpectrum { velocity, power })
    }
}
