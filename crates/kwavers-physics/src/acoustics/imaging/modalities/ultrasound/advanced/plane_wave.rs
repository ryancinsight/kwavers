//! Plane Wave Imaging (PWI) Reconstruction
//!
//! ## Algorithm
//!
//! 1. Transmit a plane wave tilted by θ from the array normal
//! 2. Receive on all elements simultaneously
//! 3. For each image point `(x, z)` and element `x_e`, sample the RF at the
//!    round-trip delay `τ = (x sin θ + z cos θ + √((x − x_e)² + z²))/c`
//!    (transmit leg plus receive leg, Montaldo et al. 2009, §II, eq. 1)
//! 4. Sum the delayed RF samples coherently (delay-and-sum)
//!
//! The time origin is the instant the tilted wavefront crosses the array
//! centre `x = 0`, the convention of
//! `kwavers_transducer::ultrafast::UltrafastPlaneWave::transmission_delays`.
//!
//! ## References
//!
//! - Montaldo et al. (2009), "Coherent plane-wave compounding"

use kwavers_core::constants::fundamental::SOUND_SPEED_TISSUE;
use kwavers_core::constants::numerical::MHZ_TO_HZ;
use kwavers_math::geometry::delays::plane_wave_compounding_delay;
use leto::{Array2, Array3};

/// Plane wave imaging configuration
#[derive(Debug, Clone)]
pub struct UltrasoundPlaneWaveConfig {
    /// Transmit angle (radians)
    pub tx_angle: f64,
    /// Number of elements
    pub num_elements: usize,
    /// Element spacing (m)
    pub element_spacing: f64,
    /// Sound speed (m/s)
    pub sound_speed: f64,
    /// Center frequency (Hz)
    pub frequency: f64,
    /// Sampling frequency (Hz)
    pub sampling_frequency: f64,
}

impl Default for UltrasoundPlaneWaveConfig {
    fn default() -> Self {
        Self {
            tx_angle: 0.0,
            num_elements: 64,
            element_spacing: 0.3e-3,
            sound_speed: SOUND_SPEED_TISSUE,
            frequency: 5.0 * MHZ_TO_HZ,
            sampling_frequency: 40.0 * MHZ_TO_HZ,
        }
    }
}

/// Plane Wave Imaging reconstruction
#[derive(Debug)]
pub struct PlaneWaveReconstruction {
    config: UltrasoundPlaneWaveConfig,
}

impl PlaneWaveReconstruction {
    /// Create new PWI reconstruction
    #[must_use]
    pub fn new(config: UltrasoundPlaneWaveConfig) -> Self {
        Self { config }
    }

    /// Reconstruct a PWI image from RF data by delay-and-sum.
    ///
    /// `rf_data[[sample, element]]` is real RF; `image_grid[[0, i, j]]` and
    /// `image_grid[[1, i, j]]` are the pixel `x` and `z` \[m\]. Each pixel is
    /// `|Σ_e rf_e(τ_e)|` with `τ_e` from
    /// [`plane_wave_compounding_delay`] at `tx_angle`, sampled by linear
    /// interpolation; delays outside the record are skipped.
    #[must_use]
    pub fn reconstruct(&self, rf_data: &Array2<f64>, image_grid: &Array3<f64>) -> Array2<f64> {
        let [n_samples, n_elements] = rf_data.shape();
        let [_, height, width] = image_grid.shape();
        let fs = self.config.sampling_frequency;
        let last_sample = n_samples.saturating_sub(1) as f64;

        let mut image = Array2::<f64>::zeros([height, width]);

        for i in 0..height {
            for j in 0..width {
                let x = image_grid[[0, i, j]];
                let z = image_grid[[1, i, j]];

                let mut sum = 0.0;
                for elem in 0..n_elements {
                    let elem_x =
                        (elem as f64 - (n_elements - 1) as f64 / 2.0) * self.config.element_spacing;
                    let delay = plane_wave_compounding_delay(
                        x,
                        z,
                        elem_x,
                        self.config.tx_angle,
                        self.config.sound_speed,
                    );
                    let index = delay * fs;
                    if !(0.0..=last_sample).contains(&index) {
                        continue;
                    }
                    let lo = index.floor() as usize;
                    let hi = (lo + 1).min(n_samples - 1);
                    let frac = index - lo as f64;
                    sum += (1.0 - frac).mul_add(rf_data[[lo, elem]], frac * rf_data[[hi, elem]]);
                }

                image[[i, j]] = sum.abs();
            }
        }

        image
    }
}
