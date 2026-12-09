//! Configuration types for 3D beamforming operations
//!
//! This module defines the configuration structures and enums for 3D beamforming,
//! including algorithm selection, apodization windows, and performance metrics.

use aequitas::systems::si::quantities::Frequency as SiFrequency;
use aequitas::systems::si::units::Megahertz;
use kwavers_core::constants::fundamental::SOUND_SPEED_TISSUE;
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_transducer::beamforming::BeamformingCoreConfig;

/// 3D beamforming algorithm types optimized for volumetric imaging
#[derive(Debug, Clone)]
pub enum BeamformingAlgorithm3D {
    /// Delay-and-Sum with dynamic focusing and apodization
    DelayAndSum {
        /// Dynamic focusing enabled
        dynamic_focusing: bool,
        /// Apodization window type
        apodization: Beamforming3dApodizationWindow,
        /// Sub-volume processing for memory efficiency
        sub_volume_size: Option<(usize, usize, usize)>,
    },
    /// Minimum Variance Distortionless Response (MVDR) for 3D
    MVDR3D {
        /// Diagonal loading factor
        diagonal_loading: f64,
        /// Subarray size for covariance estimation
        subarray_size: [usize; 3],
    },
    /// Synthetic Aperture Focusing Technique (SAFT) for 3D
    SAFT3D {
        /// Virtual source density
        virtual_sources: usize,
    },
}

/// Apodization windows for sidelobe reduction in 3D beamforming
#[derive(Debug, Clone)]
pub enum Beamforming3dApodizationWindow {
    /// Rectangular window (no apodization)
    Rectangular,
    /// Hamming window
    Hamming,
    /// Hann window
    Hann,
    /// Blackman window
    Blackman,
    /// Gaussian window with specified sigma
    Gaussian { sigma: f64 },
    /// Custom window function
    Custom(Vec<f64>),
}

impl Beamforming3dApodizationWindow {
    /// Convert window type to u32 identifier for GPU shaders
    #[must_use]
    pub fn to_shader_id(&self) -> u32 {
        match self {
            Self::Rectangular => 0,
            Self::Hamming => 1,
            Self::Hann => 2,
            Self::Blackman => 3,
            Self::Gaussian { .. } => 4,
            Self::Custom(_) => 5,
        }
    }
}

/// Configuration for 3D beamforming operations
#[derive(Debug, Clone)]
pub struct BeamformingConfig3D {
    /// Base 2D configuration
    pub base_config: BeamformingCoreConfig,
    /// Volume dimensions (nx, ny, nz)
    pub volume_dims: (usize, usize, usize),
    /// Voxel spacing in meters (dx, dy, dz)
    pub voxel_spacing: (f64, f64, f64),
    /// Number of transducer elements in 3D array
    pub num_elements_3d: (usize, usize, usize),
    /// Element spacing in 3D (sx, sy, sz)
    pub element_spacing_3d: (f64, f64, f64),
    /// Center frequency for beamforming (Hz)
    pub center_frequency: f64,
    /// Sampling frequency (Hz)
    pub sampling_frequency: f64,
    /// Sound speed in tissue (m/s)
    pub sound_speed: f64,
    /// Plane-wave transmit steering angles per compounded frame, as
    /// `(θ_xz, θ_yz)` pairs in radians: θ_xz steers in the x–z plane,
    /// θ_yz in the y–z plane. Frame `f` uses entry `min(f, len − 1)`
    /// (one entry broadcasts to all frames; otherwise supply one per frame).
    /// An empty list means broadside (0, 0) for every frame. The transmit time-of-flight from
    /// the array reference plane (through the array centre, normal +z) to
    /// a voxel **r**_v is `(r_v · u) / c` with unit direction
    /// `u = (sin θ_xz · cos θ_yz, sin θ_yz, cos θ_xz · cos θ_yz)`.
    pub transmit_steering_angles: Vec<(f64, f64)>,
    /// GPU device selection
    pub gpu_device: Option<String>,
    /// Enable real-time streaming
    pub enable_streaming: bool,
    /// Streaming buffer size (number of frames)
    pub streaming_buffer_size: usize,
}

impl Default for BeamformingConfig3D {
    fn default() -> Self {
        Self {
            base_config: BeamformingCoreConfig::default(),
            volume_dims: (128, 128, 128),
            voxel_spacing: (0.5e-3, 0.5e-3, 0.5e-3), // 0.5mm isotropic voxels
            num_elements_3d: (32, 32, 16),           // 32x32x16 = 16,384 elements
            element_spacing_3d: (0.3e-3, 0.3e-3, 0.5e-3), // λ/2 spacing at ~2.5MHz
            center_frequency: SiFrequency::<f64>::from_unit::<Megahertz>(2.5).into_base(),
            sampling_frequency: 50e6,
            sound_speed: SOUND_SPEED_TISSUE,
            transmit_steering_angles: Vec::new(),
            gpu_device: None,
            enable_streaming: true,
            streaming_buffer_size: 16,
        }
    }
}

impl BeamformingConfig3D {
    /// Validate static plane-wave steering metadata before reconstruction.
    ///
    /// # Errors
    /// Returns an error for an empty acquisition, nonfinite angles, or a
    /// steering list that is neither empty, broadcast, nor one per frame.
    pub fn validate_transmit_frames(&self, frames: usize) -> KwaversResult<()> {
        let count = self.transmit_steering_angles.len();
        if frames == 0 || (count > 1 && count != frames) {
            return Err(KwaversError::InvalidInput(format!(
                "Invalid plane-wave frame metadata: {frames} frames, {count} steering entries"
            )));
        }
        if self
            .transmit_steering_angles
            .iter()
            .any(|&(theta, phi)| !theta.is_finite() || !phi.is_finite())
        {
            return Err(KwaversError::InvalidInput(
                "Plane-wave steering angles must be finite".to_owned(),
            ));
        }
        Ok(())
    }

    /// Steering angles `(θ_xz, θ_yz)` (radians) for compounded frame
    /// `frame`: entry `min(frame, len − 1)` of
    /// [`Self::transmit_steering_angles`], or broadside `(0.0, 0.0)` when
    /// the list is empty.
    #[must_use]
    pub fn steering_angles_for_frame(&self, frame: usize) -> (f64, f64) {
        if self.transmit_steering_angles.is_empty() {
            (0.0, 0.0)
        } else {
            self.transmit_steering_angles[frame.min(self.transmit_steering_angles.len() - 1)]
        }
    }

    /// Unit transmit direction for frame `frame`:
    /// `u = (sin θ_xz · cos θ_yz, sin θ_yz, cos θ_xz · cos θ_yz)`.
    /// Broadside is `(0, 0, 1)`.
    #[must_use]
    pub fn transmit_direction_for_frame(&self, frame: usize) -> [f64; 3] {
        let (theta, phi) = self.steering_angles_for_frame(frame);
        [theta.sin() * phi.cos(), phi.sin(), theta.cos() * phi.cos()]
    }

    /// Transmit time-of-flight (s) for frame `frame`'s plane wave from
    /// the array reference plane (through the array centre, normal +z) to
    /// `voxel` (m): `(r_v · u) / c`. Negative for voxels behind the
    /// reference plane; the round-trip delay `τ_tx + |r_v − r_i| / c`
    /// stays non-negative for voxels in front of every element plane.
    #[must_use]
    pub fn transmit_time_of_flight(&self, frame: usize, voxel: [f64; 3]) -> f64 {
        let u = self.transmit_direction_for_frame(frame);
        (voxel[0] * u[0] + voxel[1] * u[1] + voxel[2] * u[2]) / self.sound_speed
    }
}

/// Performance metrics for beamforming operations
#[derive(Debug, Default)]
pub struct BeamformingMetrics {
    /// Processing time per volume (ms)
    pub processing_time_ms: f64,
    /// GPU memory usage (MB)
    pub gpu_memory_mb: f64,
    /// CPU memory usage (MB)
    pub cpu_memory_mb: f64,
    /// Reconstruction rate (volumes/second)
    pub reconstruction_rate: f64,
    /// Dynamic range achieved (dB)
    pub dynamic_range_db: f64,
    /// Signal-to-noise ratio (dB)
    pub snr_db: f64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_beamforming_config_3d_default() {
        let config = BeamformingConfig3D::default();
        assert_eq!(config.volume_dims, (128, 128, 128));
        assert_eq!(config.num_elements_3d, (32, 32, 16));
        assert_eq!(config.center_frequency, 2500000.0);
    }

    #[test]
    fn test_transmit_direction_broadside_default() {
        let config = BeamformingConfig3D::default();
        assert_eq!(config.steering_angles_for_frame(0), (0.0, 0.0));
        assert_eq!(config.steering_angles_for_frame(7), (0.0, 0.0));
        assert_eq!(config.transmit_direction_for_frame(3), [0.0, 0.0, 1.0]);
        // Broadside transmit time-of-flight to a voxel at depth z is z / c.
        let tof = config.transmit_time_of_flight(0, [0.0, 0.0, 0.015]);
        assert!((tof - 0.015 / config.sound_speed).abs() < 1e-12);
    }

    #[test]
    fn test_transmit_direction_steered_and_reuse_last() {
        let theta = 20.0_f64.to_radians();
        let config = BeamformingConfig3D {
            transmit_steering_angles: vec![(theta, 0.0)],
            ..BeamformingConfig3D::default()
        };
        // Frames past the end of the list reuse the last entry.
        assert_eq!(config.steering_angles_for_frame(5), (theta, 0.0));
        let u = config.transmit_direction_for_frame(0);
        assert!((u[0] - theta.sin()).abs() < 1e-12);
        assert!((u[1]).abs() < 1e-12);
        assert!((u[2] - theta.cos()).abs() < 1e-12);
        // τ_tx for voxel (x, 0, z) is (z·cos θ + x·sin θ) / c.
        let tof = config.transmit_time_of_flight(0, [6e-3, 0.0, 12e-3]);
        let expected = (12e-3 * theta.cos() + 6e-3 * theta.sin()) / config.sound_speed;
        assert!((tof - expected).abs() < 1e-12);
    }

    #[test]
    fn test_metrics_default() {
        let metrics = BeamformingMetrics::default();
        assert_eq!(metrics.processing_time_ms, 0.0);
        assert_eq!(metrics.gpu_memory_mb, 0.0);
        assert_eq!(metrics.reconstruction_rate, 0.0);
    }

    #[test]
    fn test_algorithm_variants() {
        let _das = BeamformingAlgorithm3D::DelayAndSum {
            dynamic_focusing: true,
            apodization: Beamforming3dApodizationWindow::Hamming,
            sub_volume_size: Some((64, 64, 64)),
        };

        let _mvdr = BeamformingAlgorithm3D::MVDR3D {
            diagonal_loading: 0.01,
            subarray_size: [8, 8, 4],
        };

        let _saft = BeamformingAlgorithm3D::SAFT3D {
            virtual_sources: 100,
        };
    }

    #[test]
    fn test_apodization_window_variants() {
        let _rect = Beamforming3dApodizationWindow::Rectangular;
        let _hamming = Beamforming3dApodizationWindow::Hamming;
        let _hann = Beamforming3dApodizationWindow::Hann;
        let _blackman = Beamforming3dApodizationWindow::Blackman;
        let _gaussian = Beamforming3dApodizationWindow::Gaussian { sigma: 0.5 };
        let _custom = Beamforming3dApodizationWindow::Custom(vec![1.0, 0.8, 0.6]);
    }

    #[test]
    fn test_apodization_window_shader_id() {
        assert_eq!(
            Beamforming3dApodizationWindow::Rectangular.to_shader_id(),
            0
        );
        assert_eq!(Beamforming3dApodizationWindow::Hamming.to_shader_id(), 1);
        assert_eq!(Beamforming3dApodizationWindow::Hann.to_shader_id(), 2);
        assert_eq!(Beamforming3dApodizationWindow::Blackman.to_shader_id(), 3);
        assert_eq!(
            Beamforming3dApodizationWindow::Gaussian { sigma: 0.5 }.to_shader_id(),
            4
        );
        assert_eq!(
            Beamforming3dApodizationWindow::Custom(vec![]).to_shader_id(),
            5
        );
    }
}
