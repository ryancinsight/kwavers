//! Reconstruction configuration types and traits

use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_grid::Grid;
use leto::{Array2, Array3};
use serde::{Deserialize, Serialize};

/// Reconstruction configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReconstructionConfig {
    /// Speed of sound in medium (m/s)
    pub sound_speed: f64,
    /// Sampling frequency (Hz)
    pub sampling_frequency: f64,
    /// Reconstruction algorithm
    pub algorithm: ReconstructionAlgorithm,
    /// Filter type for reconstruction
    pub filter: ReconstructionFilterType,
    /// Interpolation method
    pub interpolation: ReconstructionInterpolationMethod,
}

impl Default for ReconstructionConfig {
    fn default() -> Self {
        use kwavers_core::constants::fundamental::SOUND_SPEED_TISSUE;
        Self {
            sound_speed: SOUND_SPEED_TISSUE, // Typical speed of sound in water/soft tissue
            sampling_frequency: 40e6,        // 40 MHz typical for ultrasound imaging
            algorithm: ReconstructionAlgorithm::BackProjection,
            filter: ReconstructionFilterType::Hamming,
            interpolation: ReconstructionInterpolationMethod::Linear,
        }
    }
}

impl ReconstructionConfig {
    /// Validate the configuration before reconstruction.
    ///
    /// # Errors
    /// - Returns `KwaversError::FeatureNotAvailable` if the interpolation
    ///   method has no kernel (see
    ///   [`ReconstructionInterpolationMethod::ensure_supported`]).
    pub fn validate(&self) -> KwaversResult<()> {
        self.interpolation.ensure_supported()
    }
}

/// Reconstruction algorithms
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ReconstructionAlgorithm {
    /// Universal back-projection algorithm
    UniversalBackProjection,
    /// Back-projection algorithm
    BackProjection,
    /// Filtered back-projection
    FilteredBackProjection,
    /// Time reversal
    PhotoacousticTimeReversal,
    /// Fourier-domain reconstruction
    FourierDomain,
    /// Iterative reconstruction
    Iterative { iterations: usize },
    /// Full Waveform Inversion for seismic imaging
    FullWaveformInversion,
    /// Reverse Time Migration for seismic imaging
    ReverseTimeMigration,
}

/// Filter types for reconstruction
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ReconstructionFilterType {
    /// No filtering
    None,
    /// Ram-Lak filter
    RamLak,
    /// Shepp-Logan filter
    SheppLogan,
    /// Cosine filter
    Cosine,
    /// Hamming window
    Hamming,
    /// Hann window
    Hann,
}

/// Interpolation methods
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ReconstructionInterpolationMethod {
    /// Nearest neighbor
    NearestNeighbor,
    /// Linear interpolation
    Linear,
    /// Cubic interpolation (no kernel yet; refused by
    /// [`Self::ensure_supported`])
    Cubic,
    /// Sinc interpolation (no kernel yet; refused by
    /// [`Self::ensure_supported`])
    Sinc,
}

impl ReconstructionInterpolationMethod {
    /// Check that this method has an implemented kernel.
    ///
    /// `Cubic` and `Sinc` stay in the enum so saved configurations still
    /// deserialize, but they are refused rather than silently replaced by
    /// trilinear interpolation (kwavers#1695).
    ///
    /// # Errors
    /// - Returns `KwaversError::FeatureNotAvailable` for `Cubic` and `Sinc`.
    pub fn ensure_supported(&self) -> KwaversResult<()> {
        match self {
            Self::NearestNeighbor | Self::Linear => Ok(()),
            Self::Cubic | Self::Sinc => Err(KwaversError::FeatureNotAvailable(format!(
                "{self:?} reconstruction interpolation has no kernel; use Linear or NearestNeighbor"
            ))),
        }
    }
}

/// Base trait for all reconstruction methods
pub trait Reconstructor {
    /// Perform reconstruction from sensor data
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    fn reconstruct(
        &self,
        sensor_data: &Array2<f64>, // [sensors x time_steps]
        sensor_positions: &[[f64; 3]],
        grid: &Grid,
        config: &ReconstructionConfig,
    ) -> KwaversResult<Array3<f64>>;

    /// Get reconstruction type name
    fn name(&self) -> &str;
}
