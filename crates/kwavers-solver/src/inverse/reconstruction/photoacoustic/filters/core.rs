//! Core filter operations for photoacoustic reconstruction
//!
//! This module provides the main Filters struct and frequency-domain
//! filtering operations (bandpass, envelope detection, FBP filters).

use super::spatial;
use crate::reconstruction::filters::filter_traces;
use crate::reconstruction::ReconstructionFilterType;
use apollo::{fft_1d_leto, ifft_1d_leto};
use kwavers_core::error::KwaversResult;
use kwavers_signal::analytic;
use leto::Array1 as LetoArray1;
use leto::{Array1, Array2, Array3};

use crate::reconstruction::photoacoustic::config::ReconstructionPhotoacousticConfig;

/// Filter operations for photoacoustic reconstruction
#[derive(Debug)]
pub struct Filters {
    filter_type: ReconstructionFilterType,
}

impl Filters {
    /// Create new filter operations
    #[must_use]
    pub fn new(_config: &ReconstructionPhotoacousticConfig) -> Self {
        Self {
            filter_type: ReconstructionFilterType::RamLak, // Default filter type
        }
    }

    /// Set filter type
    ///
    /// # Note
    /// This method is exposed for testing. Prefer setting filter type through configuration.
    #[doc(hidden)]
    pub fn set_filter_type(&mut self, filter_type: ReconstructionFilterType) {
        self.filter_type = filter_type;
    }

    /// Apply bandpass filter to sensor data
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    ///
    /// # Panics
    ///
    /// Panics if a caller-supplied shape or an internal solver state violates
    /// the precondition required by this operation.
    pub fn apply_bandpass_filter(
        &self,
        data: &Array2<f64>,
        bandpass: [f64; 2],
        sampling_frequency: f64,
    ) -> KwaversResult<Array2<f64>> {
        let [n_samples, n_sensors] = data.shape();
        let mut filtered = Array2::zeros((n_samples, n_sensors));

        for sensor_idx in 0..n_sensors {
            let sensor_signal = data
                .index_axis::<1>(1, sensor_idx)
                .expect("invariant: sensor column index in range");
            let filtered_signal = Self::bandpass_filter_1d(
                sensor_signal.to_contiguous(),
                bandpass[0],
                bandpass[1],
                sampling_frequency,
            )?;

            for (i, val) in filtered_signal.iter().enumerate() {
                filtered[[i, sensor_idx]] = *val;
            }
        }

        Ok(filtered)
    }

    /// Apply 1D bandpass filter using FFT
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    fn bandpass_filter_1d(
        signal: Array1<f64>,
        low_freq: f64,
        high_freq: f64,
        sampling_freq: f64,
    ) -> KwaversResult<Array1<f64>> {
        let n = signal.len();
        if n == 0 {
            return Ok(signal);
        }

        let df = sampling_freq / n as f64;
        let mut filter = Array1::zeros(n);
        for i in 0..n {
            let freq = if i <= n / 2 {
                i as f64 * df
            } else {
                (n - i) as f64 * df
            };
            if freq >= low_freq && freq <= high_freq {
                filter[i] = 1.0;
            }
        }

        Self::apply_filter_1d(signal, &filter)
    }

    /// Apply envelope detection using Hilbert transform
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    ///
    /// # Panics
    ///
    /// Panics if a caller-supplied shape or an internal solver state violates
    /// the precondition required by this operation.
    pub fn apply_envelope_detection(&self, data: &Array2<f64>) -> KwaversResult<Array2<f64>> {
        let [n_samples, n_sensors] = data.shape();
        let mut envelope = Array2::zeros((n_samples, n_sensors));

        for sensor_idx in 0..n_sensors {
            let signal = data
                .index_axis::<1>(1, sensor_idx)
                .expect("invariant: sensor column index in range");
            let analytic_signal = analytic::hilbert_transform(
                &LetoArray1::from_vec([n_samples], signal.iter().copied().collect())
                    .expect("photoacoustic signal length must match its Leto shape"),
            );

            for (i, val) in analytic_signal.iter().enumerate() {
                envelope[[i, sensor_idx]] = val.norm();
            }
        }

        Ok(envelope)
    }

    /// Apply the configured FBP filter to time-major data (`[time, sensor]`).
    ///
    /// Every filter type uses the single ramp-family response of
    /// [`ReconstructionFilterType::response`], applied along the time axis.
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    pub fn apply_fbp_filter(&self, data: &Array2<f64>) -> KwaversResult<Array2<f64>> {
        // The response depends on the bin index only, so any positive sampling
        // frequency gives the same filter.
        filter_traces(data.view(), &self.filter_type, 0, 1.0)
    }

    /// Apply filter in frequency domain
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    fn apply_filter_1d(signal: Array1<f64>, filter: &Array1<f64>) -> KwaversResult<Array1<f64>> {
        let n = signal.len();
        let leto_signal =
            LetoArray1::from_shape_vec([n], signal.iter().cloned().collect::<Vec<_>>())
                .expect("photoacoustic filter signal length must match its Leto shape");
        let mut complex_signal = fft_1d_leto(leto_signal.view());

        // Apply filter
        let spectrum = complex_signal
            .as_slice_mut()
            .expect("Apollo 1-D FFT output must be contiguous");
        for (i, val) in spectrum.iter_mut().enumerate() {
            *val *= filter[i];
        }

        let reconstructed = ifft_1d_leto(complex_signal.view()).into_vec();
        Ok(Array1::from_vec(reconstructed.len(), reconstructed)
            .expect("invariant: reconstructed signal length well-formed"))
    }

    /// Apply reconstruction filter for regularization and denoising
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    pub fn apply_reconstruction_filter(&self, image: &Array3<f64>) -> KwaversResult<Array3<f64>> {
        // Apply 3D Gaussian filter for noise reduction
        const GAUSSIAN_SIGMA: f64 = 1.0; // Standard deviation in voxels
        const KERNEL_RADIUS: usize = 3; // 7x7x7 kernel
        const WINDOW_RADIUS: usize = 2;
        const INTENSITY_SIGMA: f64 = 0.1; // Relative to data range

        // Apply Gaussian filtering using separable implementation
        let gaussian_filtered =
            spatial::apply_gaussian_filter(image, GAUSSIAN_SIGMA, KERNEL_RADIUS)?;

        // Apply edge-preserving bilateral filter for better feature preservation
        let bilateral_filtered = spatial::apply_bilateral_filter(
            &gaussian_filtered,
            GAUSSIAN_SIGMA,
            WINDOW_RADIUS,
            INTENSITY_SIGMA,
        )?;

        Ok(bilateral_filtered)
    }
}
