//! Autocorrelation-Based Velocity Estimation
//!
//! Implements the Kasai autocorrelation method for real-time color flow imaging.
//! This is the industry-standard approach for 2D Doppler velocity estimation.
//!
//! # Algorithm
//!
//! Given an ensemble of `N` complex I/Q signals at a spatial location:
//!
//! 1. Compute lag-1 autocorrelation: `R₁ = Σ(conj(I_n) * I_{n+1})`
//! 2. Extract phase: `φ = atan2(Im(R₁), Re(R₁))`
//! 3. Convert to velocity: `v = (φ * c) / (4π * f₀ * T_prf * cos(θ))`
//!
//! # References
//!
//! - Kasai, C. et al. (1985). "Real-time two-dimensional blood flow imaging using an autocorrelation technique".
//!   *IEEE Transactions on Sonics and Ultrasonics*, 32(3), 458-464.
//! - Loupas, T. et al. (1995). "An axial velocity estimator for ultrasound blood flow imaging".
//!   *IEEE Transactions on Ultrasonics, Ferroelectrics and Frequency Control*, 42(4), 672-688.

use aequitas::systems::si::quantities::{Angle, Dimensionless, Frequency, Velocity};
use eunomia::Complex64;
use kwavers_core::constants::fundamental::SOUND_SPEED_TISSUE;
#[cfg(test)]
use kwavers_core::constants::numerical::FOUR_PI;
use kwavers_core::error::{KwaversError, KwaversResult};
use leto::{Array2, ArrayView3};

/// Configuration for autocorrelation velocity estimation
#[derive(Debug, Clone)]
pub struct AutocorrelationConfig {
    /// Transmitted center frequency (Hz)
    pub center_frequency: Frequency,

    /// Pulse repetition frequency (Hz)
    pub prf: Frequency,

    /// Speed of sound in tissue (m/s)
    pub sound_speed: Velocity,

    /// Beam-to-flow angle (radians)
    /// 0 = flow parallel to beam, π/2 = perpendicular
    pub beam_angle: Angle,

    /// Ensemble size (number of pulses to average)
    pub ensemble_size: usize,

    /// Variance threshold for flow detection
    /// Velocities with variance above this are rejected
    pub variance_threshold: Dimensionless,
}

impl Default for AutocorrelationConfig {
    fn default() -> Self {
        Self {
            center_frequency: Frequency::from_unit::<aequitas::systems::si::units::Megahertz>(5.0), // 5 MHz
            prf: Frequency::from_base(4e3), // 4 kHz
            sound_speed: Velocity::from_base(SOUND_SPEED_TISSUE), // m/s
            beam_angle: Angle::from_base(0.0), // Parallel to beam
            ensemble_size: 10,
            variance_threshold: Dimensionless::from_base(0.5), // Reject high-variance estimates
        }
    }
}

impl AutocorrelationConfig {
    /// Create configuration for cardiac imaging
    #[must_use]
    pub fn cardiac() -> Self {
        Self {
            center_frequency: Frequency::from_base(super::DopplerDefaults::CARDIAC_FREQUENCY),
            prf: Frequency::from_base(super::DopplerDefaults::CARDIAC_PRF),
            ensemble_size: super::DopplerDefaults::CARDIAC_ENSEMBLE_SIZE,
            ..Default::default()
        }
    }

    /// Create configuration for vascular imaging
    #[must_use]
    pub fn vascular() -> Self {
        Self {
            center_frequency: Frequency::from_base(super::DopplerDefaults::VASCULAR_FREQUENCY),
            prf: Frequency::from_base(super::DopplerDefaults::VASCULAR_PRF),
            ensemble_size: super::DopplerDefaults::VASCULAR_ENSEMBLE_SIZE,
            ..Default::default()
        }
    }

    /// Calculate Nyquist velocity limit (maximum unambiguous velocity)
    ///
    /// # Errors
    ///
    /// Returns `KwaversError::InvalidInput` when the variance threshold lies outside `[0, 1]`, the
    /// ensemble size is below two, the beam angle is
    /// perpendicular to flow, or the carrier, sound speed or PRF is not
    /// finite and positive.
    pub fn nyquist_velocity(&self) -> KwaversResult<Velocity> {
        Ok(Velocity::from_base(
            self.scale()?
                .velocity(Frequency::from_base(self.prf.into_base() / 2.))
                .into_base()
                .abs(),
        ))
    }

    fn scale(&self) -> KwaversResult<super::Convention> {
        if !(0.0..=1.0).contains(&self.variance_threshold.into_base()) || self.ensemble_size < 2 {
            return Err(KwaversError::InvalidInput(
                "invalid variance threshold or ensemble size".into(),
            ));
        }
        super::Convention::new(
            self.center_frequency,
            self.sound_speed,
            self.beam_angle,
            self.prf,
        )
    }

    /// Calculate velocity resolution (minimum detectable velocity difference).
    ///
    /// The autocorrelation phase is resolved into `ensemble_size` spectral bins
    /// spanning the full unambiguous range `[-v_nyq, +v_nyq]`, so the bin width
    /// is `Δv = 2·v_nyq / N = c·PRF / (2·f₀·N·cosθ)`. (Velocity resolution
    /// *improves* — gets smaller — with a larger ensemble, not with PRF in the
    /// denominator.)
    ///
    /// # Errors
    ///
    /// Propagates the configuration errors of [`Self::nyquist_velocity`].
    pub fn velocity_resolution(&self) -> KwaversResult<Velocity> {
        Ok(Velocity::from_base(
            2.0 * self.nyquist_velocity()?.into_base() / (self.ensemble_size as f64),
        ))
    }
}

/// Autocorrelation-based velocity estimator
///
/// Estimates blood flow velocities from complex I/Q ultrasound signals using
/// the Kasai autocorrelation method.
#[derive(Debug, Clone)]
pub struct AutocorrelationEstimator {
    config: AutocorrelationConfig,
}

/// Doppler maps computed from one lag-one autocorrelation traversal.
///
/// All arrays have shape `(n_depths, n_beams)`. `power` is the lag-zero power
/// `mean(|I_n|²)` over the same `N - 1` samples used by
/// `R₁ = mean(conj(I_n) * I_{n+1})`; this shared window keeps the normalized
/// variance denominator physically consistent with the returned power map.
#[derive(Debug, Clone)]
pub struct AutocorrelationEstimate {
    /// Axial velocity map in metres per second.
    pub velocity: Array2<f64>,
    /// Normalized coherence-loss map `max(0, 1 - |R₁| / R₀)`.
    pub variance: Array2<f64>,
    /// Lag-zero I/Q signal-power map.
    pub power: Array2<f64>,
}

impl AutocorrelationEstimator {
    /// Create a new autocorrelation estimator
    #[must_use]
    pub fn new(config: AutocorrelationConfig) -> Self {
        Self { config }
    }

    /// Estimate velocity from complex I/Q signal ensemble
    ///
    /// # Arguments
    ///
    /// * `iq_data` - Complex I/Q signals, shape: (ensemble_size, n_depths, n_beams)
    ///
    /// # Returns
    ///
    /// Tuple of (velocity, variance) arrays, each with shape (n_depths, n_beams)
    ///
    /// # Example
    ///
    /// ```ignore
    /// use kwavers_analysis::signal_processing::doppler::{AutocorrelationEstimator, AutocorrelationConfig};
    /// use leto::Array3;
    /// use eunomia::Complex64;
    ///
    /// let config = AutocorrelationConfig::vascular();
    /// let estimator = AutocorrelationEstimator::new(config);
    ///
    /// // I/Q data: 8 pulses × 256 depths × 64 beams
    /// let iq_data = Array3::<Complex64>::zeros((8, 256, 64));
    ///
    /// let (velocity, variance) = estimator.estimate(&iq_data.view())?;
    /// ```
    /// # Errors
    /// - Returns [`KwaversError::Validation`] if the precondition for a Validation-class constraint is violated.
    ///
    pub fn estimate(
        &self,
        iq_data: &ArrayView3<Complex64>,
    ) -> KwaversResult<(Array2<f64>, Array2<f64>)> {
        let estimate = self.estimate_with_power(iq_data)?;
        Ok((estimate.velocity, estimate.variance))
    }

    /// Estimate velocity, normalized variance, and lag-zero signal power.
    ///
    /// The returned phase convention follows
    /// `R₁ = mean(conj(I_n) * I_{n+1})`. A positive slow-time phase progression
    /// consequently produces a positive axial velocity.
    ///
    /// # Errors
    ///
    /// Returns [`KwaversError::Validation`] when the I/Q ensemble is shorter
    /// than two pulses or does not match the configured ensemble size.
    pub fn estimate_with_power(
        &self,
        iq_data: &ArrayView3<Complex64>,
    ) -> KwaversResult<AutocorrelationEstimate> {
        let [ensemble_size, n_depths, n_beams] = iq_data.shape();

        if ensemble_size < 2 {
            return Err(KwaversError::Validation(
                kwavers_core::error::ValidationError::InvalidParameter {
                    parameter: "ensemble_size".to_owned(),
                    reason: "Ensemble size must be at least 2 for autocorrelation".to_owned(),
                },
            ));
        }

        if ensemble_size != self.config.ensemble_size {
            return Err(KwaversError::Validation(
                kwavers_core::error::ValidationError::InvalidParameter {
                    parameter: "ensemble_size".to_owned(),
                    reason: format!(
                        "Expected ensemble size {}, got {}",
                        self.config.ensemble_size, ensemble_size
                    ),
                },
            ));
        }

        let scale = self.config.scale()?;
        let mut velocity = Array2::<f64>::zeros((n_depths, n_beams));
        let mut variance = Array2::<f64>::zeros((n_depths, n_beams));
        let mut power = Array2::<f64>::zeros((n_depths, n_beams));

        // Process each spatial location
        for depth in 0..n_depths {
            for beam in 0..n_beams {
                let (v, var, pwr) = self.estimate_at_point(iq_data, depth, beam, scale);
                velocity[[depth, beam]] = v;
                variance[[depth, beam]] = var;
                power[[depth, beam]] = pwr;
            }
        }

        Ok(AutocorrelationEstimate {
            velocity,
            variance,
            power,
        })
    }

    /// Estimate velocity at a single spatial point
    fn estimate_at_point(
        &self,
        iq_data: &ArrayView3<Complex64>,
        depth: usize,
        beam: usize,
        scale: super::Convention,
    ) -> (f64, f64, f64) {
        let ensemble_size = iq_data.shape()[0];

        // Compute lag-1 autocorrelation: R₁ = Σ(conj(I_n) * I_{n+1})
        let mut r1 = Complex64::new(0.0, 0.0);
        let mut power = 0.0;

        let mut sample_n = iq_data[[0, depth, beam]];
        for n in 0..(ensemble_size - 1) {
            let sample_n1 = iq_data[[n + 1, depth, beam]];

            r1 += sample_n.conj() * sample_n1;
            power += sample_n.norm_sqr();
            sample_n = sample_n1;
        }

        // Average autocorrelation
        let n_samples = (ensemble_size - 1) as f64;
        r1 /= n_samples;
        power /= n_samples;

        // Extract phase: φ = atan2(Im(R₁), Re(R₁))
        let phase = r1.im.atan2(r1.re);

        // Convert phase to velocity
        let velocity = scale.phase_velocity(phase).into_base();

        // Estimate variance from autocorrelation magnitude
        // Normalized variance: (1 - |R₁|/R₀)
        let r0 = power; // Lag-0 autocorrelation (signal power)
        let r1_magnitude = r1.norm();
        let normalized_variance = if r0 > 1e-10 {
            (1.0 - r1_magnitude / r0).max(0.0)
        } else {
            1.0 // High variance if no signal
        };

        (velocity, normalized_variance, power)
    }

    /// Apply variance-based quality filtering
    ///
    /// Rejects velocity estimates with variance above threshold
    #[must_use]
    pub fn filter_by_variance(
        &self,
        velocity: &Array2<f64>,
        variance: &Array2<f64>,
    ) -> Array2<f64> {
        let mut filtered = velocity.clone();

        for ([i, j], var) in variance.indexed_iter() {
            if *var > self.config.variance_threshold.into_base() {
                filtered[[i, j]] = 0.0; // Reject high-variance estimate
            }
        }

        filtered
    }
}

#[cfg(test)]
mod tests;
