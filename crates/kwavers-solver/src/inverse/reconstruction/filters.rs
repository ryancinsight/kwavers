//! Reconstruction filters: one ramp-family frequency response for every route.
//!
//! Filtered back-projection multiplies each trace's spectrum by a ramp `|f|`,
//! optionally apodized by a window of `|f|` to suppress noise near Nyquist
//! (Kak & Slaney 1988, *Principles of Computerized Tomographic Imaging*,
//! ch. 3, Eq. 43 and Table 3.1). With `ν = |f| / f_N`:
//!
//! | filter      | `H(ν)`                          |
//! |-------------|---------------------------------|
//! | Ram-Lak     | `ν`                             |
//! | Shepp-Logan | `(2/π)·sin(πν/2)`               |
//! | Cosine      | `ν·cos(πν/2)`                   |
//! | Hamming     | `ν·(0.54 + 0.46·cos(πν))`       |
//! | Hann        | `ν·0.5·(1 + cos(πν))`           |
//!
//! `H` depends on `|f|` only, so positive and negative DFT bins at the same
//! frequency receive identical gain and filtered real traces stay real.

use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_signal::{apodization_value, SignalWindowType};
use leto::{Array2, ArrayView2};
use std::f64::consts::PI;

use super::config::ReconstructionFilterType;

impl ReconstructionFilterType {
    /// Gain at the normalized frequency magnitude `ν = |f| / f_N`, clamped to
    /// `[0, 1]`.
    #[must_use]
    pub fn response(&self, normalized_frequency: f64) -> f64 {
        let nu = normalized_frequency.abs().min(1.0);
        match self {
            Self::None => 1.0,
            Self::RamLak => nu,
            Self::SheppLogan => (2.0 / PI) * (PI * nu / 2.0).sin(),
            Self::Cosine => nu * (PI * nu / 2.0).cos(),
            Self::Hamming => nu * apodization_value(SignalWindowType::Hamming, nu),
            Self::Hann => nu * apodization_value(SignalWindowType::Hann, nu),
        }
    }

    /// Gain of DFT bin `index` of an `n`-sample trace in FFT order, where bin
    /// `i` and bin `n - i` carry the same `|f| = min(i, n - i)·f_s/n`.
    #[must_use]
    pub fn bin_response(&self, index: usize, n: usize) -> f64 {
        if n == 0 {
            return 0.0;
        }
        let folded = index.min(n.saturating_sub(index)) as f64;
        self.response(2.0 * folded / n as f64)
    }
}

/// Apply the reconstruction filter to sensor-major data (`[sensor, time]`).
///
/// # Errors
/// Returns [`KwaversError::InvalidInput`] if a trace cannot be addressed.
pub fn apply_reconstruction_filter(
    data: &Array2<f64>,
    filter_type: &ReconstructionFilterType,
    sampling_freq: f64,
) -> KwaversResult<Array2<f64>> {
    filter_traces(data.view(), filter_type, 1, sampling_freq)
}

/// Apply `filter_type` to every trace of `data`, where `time_axis` (0 or 1)
/// indexes time samples. [`ReconstructionFilterType::None`] copies the data.
///
/// # Errors
/// Returns [`KwaversError::InvalidInput`] for a time axis other than 0 or 1.
pub(crate) fn filter_traces(
    data: ArrayView2<f64>,
    filter_type: &ReconstructionFilterType,
    time_axis: usize,
    sampling_freq: f64,
) -> KwaversResult<Array2<f64>> {
    if time_axis > 1 {
        return Err(KwaversError::InvalidInput(
            "reconstruction filter time axis must be 0 or 1".to_owned(),
        ));
    }
    let mut filtered = data.to_contiguous();
    if *filter_type == ReconstructionFilterType::None {
        return Ok(filtered);
    }
    let lane_axis = 1 - time_axis;
    let n = data.shape()[time_axis];
    let invalid = |_| KwaversError::InvalidInput("reconstruction filter trace".to_owned());
    for lane in 0..data.shape()[lane_axis] {
        let trace = filtered
            .index_axis::<1>(lane_axis, lane)
            .map_err(invalid)?
            .to_contiguous();
        let out =
            kwavers_math::fft::apply_spectral_response_1d(&trace, sampling_freq, |i, _, _| {
                filter_type.bin_response(i, n)
            });
        filtered
            .index_axis_mut::<1>(lane_axis, lane)
            .map_err(invalid)?
            .assign(&out);
    }
    Ok(filtered)
}

#[cfg(test)]
#[path = "tests_filters.rs"]
mod tests;
