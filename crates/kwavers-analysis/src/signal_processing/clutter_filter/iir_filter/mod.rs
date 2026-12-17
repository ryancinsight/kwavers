//! IIR High-Pass Clutter Filter
//!
//! This module implements Infinite Impulse Response (IIR) high-pass filtering for
//! ultrasound Doppler clutter rejection. IIR filters are computationally efficient
//! and provide sharp cutoff characteristics with fewer coefficients than FIR filters.
//!
//! Each first-order section has unity gain at Nyquist and a zero at DC:
//!
//! ```text
//! H(z) = g (1 − z⁻¹) / (1 − α z⁻¹),  g = (1 + α)/2.
//! ```
//!
//! The pole is prewarped so that the full digital filter, including the
//! optional backward pass, has half power at the configured cutoff. Every
//! pass starts in the steady state of its first sample, so a stationary
//! clutter level produces no start-up transient (#1821).
//!
//! # References
//!
//! - Oppenheim, A. V., & Schafer, R. W. (2009). *Discrete-Time Signal Processing*. Prentice Hall.
//! - Bjaerum, S., et al. (2002). "Clutter filters adapted to tissue motion in ultrasound color flow imaging"
//! - Brands, P. J., Hoeks, A. P., Reneman, R. S., et al. (1995). "A noninvasive method to estimate wall shear rate"
//!   *Ultrasound in Medicine & Biology*, 21(2), 171-185.

use kwavers_core::error::{KwaversError, KwaversResult};
use leto::Array2;

mod section;
#[cfg(test)]
mod tests;

pub(crate) use section::HighPassSection;

/// Cycles per sample, strictly below Nyquist.
#[derive(Clone, Copy, Debug)]
pub struct NormalizedFrequency(f64);
impl NormalizedFrequency {
    /// Reject DC, nonfinite values and frequencies at or above Nyquist.
    ///
    /// # Errors
    ///
    /// Returns `KwaversError::InvalidInput` unless `0 < value < 0.5`.
    pub fn new(value: f64) -> KwaversResult<Self> {
        if value > 0. && value < 0.5 {
            Ok(Self(value))
        } else {
            Err(KwaversError::InvalidInput(
                "expected cutoff in (0, 0.5) cycles/sample".into(),
            ))
        }
    }
    /// Return cycles per sample.
    pub fn cycles_per_sample(self) -> f64 {
        self.0
    }
}

/// Configuration for IIR high-pass clutter filter
#[derive(Debug, Clone)]
pub struct IirFilterConfig {
    /// Half-power cutoff of the complete filter as a fraction of the sampling frequency.
    ///
    /// Typical values:
    /// - 0.01-0.05: Very low cutoff (removes only DC and slow drift)
    /// - 0.05-0.10: Low cutoff (typical for blood flow imaging)
    /// - 0.10-0.20: Medium cutoff (aggressive clutter rejection)
    ///
    /// The cutoff frequency should be set based on the maximum tissue
    /// velocity to avoid removing blood flow signal.
    pub cutoff_frequency: NormalizedFrequency,

    /// Filter order (1-4)
    ///
    /// Higher orders provide sharper cutoff but:
    /// - Increase computational cost
    /// - May introduce phase distortion
    /// - Can cause numerical instability
    ///
    /// First-order (default) is usually sufficient for clutter filtering.
    pub order: usize,

    /// Use zero-phase filtering (forward-backward)
    ///
    /// When true, applies filter twice (forward then backward) to eliminate
    /// phase distortion. Doubles computational cost but preserves waveform shape.
    pub zero_phase: bool,
}

impl Default for IirFilterConfig {
    fn default() -> Self {
        Self {
            cutoff_frequency: NormalizedFrequency(0.05), // 5% of sampling frequency
            order: 1,                                    // First-order for efficiency
            zero_phase: false,                           // Real-time compatible
        }
    }
}

impl IirFilterConfig {
    /// Construct from cycles per sample, rejecting values outside (0, 0.5).
    ///
    /// # Errors
    ///
    /// Returns `KwaversError::InvalidInput` unless `0 < cycles_per_sample < 0.5`.
    pub fn with_cutoff(cycles_per_sample: f64) -> KwaversResult<Self> {
        Ok(Self {
            cutoff_frequency: NormalizedFrequency::new(cycles_per_sample)?,
            ..Default::default()
        })
    }

    /// Enable zero-phase filtering
    #[must_use]
    pub fn with_zero_phase(mut self) -> Self {
        self.zero_phase = true;
        self
    }

    /// Set filter order
    #[must_use]
    pub fn with_order(mut self, order: usize) -> Self {
        self.order = order;
        self
    }

    /// Validate configuration parameters
    /// # Errors
    /// - Returns `KwaversError::InvalidInput` if the precondition for invalid or out-of-range input parameters is violated.
    ///
    pub fn validate(&self) -> KwaversResult<()> {
        if self.order == 0 || self.order > 4 {
            return Err(KwaversError::InvalidInput(format!(
                "Filter order {} must be in range [1, 4]",
                self.order
            )));
        }
        Ok(())
    }
}

/// IIR high-pass clutter filter
///
/// Removes slow-moving tissue clutter using recursive high-pass filtering.
#[derive(Debug)]
pub struct IirFilter {
    config: IirFilterConfig,
    section: HighPassSection,
}

impl IirFilter {
    /// Create a new IIR filter with given configuration.
    ///
    /// # Errors
    ///
    /// Returns an error if the cutoff or order is outside the supported range.
    pub fn new(config: IirFilterConfig) -> KwaversResult<Self> {
        config.validate()?;

        // The backward pass doubles the number of sections in the final
        // magnitude response.
        let passes = if config.zero_phase { 2 } else { 1 };
        let section = HighPassSection::half_power(
            config.cutoff_frequency.cycles_per_sample(),
            passes * config.order,
        );

        Ok(Self { config, section })
    }

    /// Apply IIR high-pass filter to slow-time data
    ///
    /// # Arguments
    ///
    /// * `slow_time_data` - Input data with shape (n_pixels, n_frames)
    ///
    /// # Returns
    ///
    /// Filtered data with same shape, with low-frequency components removed
    ///
    /// Apply the first-order sections in sequence. With zero phase enabled,
    /// apply the same sections to the reversed forward result.
    ///
    /// # Errors
    /// - Returns `KwaversError::InvalidInput` if the precondition for invalid or out-of-range input parameters is violated.
    ///
    ///
    /// # Panics
    ///
    /// Panics if a caller-supplied shape or an internal analysis state violates
    /// the precondition required by this operation.
    pub fn filter(&self, slow_time_data: &Array2<f64>) -> KwaversResult<Array2<f64>> {
        let [n_pixels, n_frames] = slow_time_data.shape();

        let min_frames = self.config.order + 1;
        if n_frames < min_frames {
            return Err(KwaversError::InvalidInput(format!(
                "Number of frames ({n_frames}) must be >= filter length ({min_frames})"
            )));
        }

        let mut filtered_data = Array2::<f64>::zeros((n_pixels, n_frames));
        let mut trace = vec![0.0; n_frames];

        for pixel_idx in 0..n_pixels {
            let signal = slow_time_data
                .index_axis::<1>(0, pixel_idx)
                .expect("row index within pixel bounds");
            for (sample, &input) in trace.iter_mut().zip(signal.iter()) {
                *sample = input;
            }

            self.apply_cascade(&mut trace);
            if self.config.zero_phase {
                trace.reverse();
                self.apply_cascade(&mut trace);
                trace.reverse();
            }

            for (t, &value) in trace.iter().enumerate() {
                filtered_data[[pixel_idx, t]] = value;
            }
        }

        Ok(filtered_data)
    }

    fn apply_cascade(&self, trace: &mut [f64]) {
        for _ in 0..self.config.order {
            self.section.apply(trace);
        }
    }
}
