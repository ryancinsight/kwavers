//! Ultrasound data acquisition for the clinical workflow orchestrator.

use super::ClinicalWorkflowOrchestrator;
#[cfg(feature = "gpu")]
use aequitas::systems::si::quantities::{Frequency, Velocity};
#[cfg(feature = "gpu")]
use aequitas::systems::si::units::{Hertz, MeterPerSecond};
use kwavers_core::constants::fundamental::SOUND_SPEED_TISSUE;
use kwavers_core::constants::numerical::MHZ_TO_HZ;
use kwavers_core::error::KwaversResult;
use leto::Array3;

use super::super::super::config::QualityPreference;
#[cfg(not(feature = "gpu"))]
use super::super::super::simulation::generate_realistic_rf_volume;
#[cfg(not(feature = "gpu"))]
use kwavers_physics::acoustics::imaging::modalities::ultrasound::{
    compute_bmode_image, UltrasoundConfig, UltrasoundMode,
};
#[cfg(not(feature = "gpu"))]
use leto::Array2;

#[cfg(feature = "gpu")]
use super::super::super::simulation::generate_realistic_rf_data;

impl ClinicalWorkflowOrchestrator {
    /// Acquire ultrasound data.
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub(super) fn acquire_ultrasound_data(&self) -> KwaversResult<Array3<f64>> {
        #[cfg(feature = "gpu")]
        {
            use kwavers_analysis::signal_processing::beamforming::three_dimensional::config::BeamformingConfig3D;
            use kwavers_physics::acoustics::imaging::modalities::ultrasound::{
                compute_bmode_image, UltrasoundConfig, UltrasoundMode,
            };
            use leto::Array2;

            let config = UltrasoundConfig {
                mode: UltrasoundMode::BMode,
                frequency: 5.0 * MHZ_TO_HZ,
                sampling_frequency: 40.0 * MHZ_TO_HZ,
                dynamic_range: 60.0,
                tgc_enabled: true,
            };

            let volume_dims = match self.config.quality_preference {
                QualityPreference::Quality => (256, 256, 128),
                QualityPreference::Balanced => (128, 128, 64),
                QualityPreference::Speed => (64, 64, 32),
            };

            let beamforming_config = BeamformingConfig3D {
                base_config: kwavers_transducer::beamforming::BeamformingCoreConfig {
                    sound_speed: Velocity::from_unit::<MeterPerSecond>(SOUND_SPEED_TISSUE),
                    sampling_frequency: Frequency::from_unit::<Hertz>(config.sampling_frequency),
                    reference_frequency: Frequency::from_unit::<Hertz>(config.frequency),
                    diagonal_loading: 0.01,
                    num_snapshots: 100,
                    spatial_smoothing: None,
                },
                volume_dims,
                voxel_spacing: (0.001, 0.001, 0.001),
                num_elements_3d: (64, 64, 1),
                element_spacing_3d: (0.0003, 0.0003, 0.0),
                center_frequency: config.frequency,
                sampling_frequency: config.sampling_frequency,
                sound_speed: SOUND_SPEED_TISSUE,
                transmit_steering_angles: Vec::new(),
                gpu_device: None,
                enable_streaming: false,
                streaming_buffer_size: 1024,
            };

            let rf_data = generate_realistic_rf_data(&beamforming_config);
            let mut bmode_volume = Array3::zeros([
                beamforming_config.volume_dims.0,
                beamforming_config.volume_dims.1,
                beamforming_config.volume_dims.2,
            ]);

            for elev in 0..beamforming_config.volume_dims.2 {
                let mut rf_slice = Array2::zeros((
                    beamforming_config.volume_dims.0,
                    beamforming_config.volume_dims.1,
                ));
                for depth in 0..beamforming_config.volume_dims.0 {
                    for lat in 0..beamforming_config.volume_dims.1 {
                        rf_slice[[depth, lat]] = rf_data[[depth, lat, elev]];
                    }
                }
                let bmode_slice = compute_bmode_image(&rf_slice, &config);
                for depth in 0..beamforming_config.volume_dims.0 {
                    for lat in 0..beamforming_config.volume_dims.1 {
                        bmode_volume[[depth, lat, elev]] = bmode_slice[[depth, lat]];
                    }
                }
            }

            Ok(bmode_volume)
        }

        #[cfg(not(feature = "gpu"))]
        {
            let config = UltrasoundConfig {
                mode: UltrasoundMode::BMode,
                frequency: 5.0 * MHZ_TO_HZ,
                sampling_frequency: 40.0 * MHZ_TO_HZ,
                dynamic_range: 60.0,
                tgc_enabled: true,
            };

            let volume_dims = match self.config.quality_preference {
                QualityPreference::Quality => (256, 256, 128),
                QualityPreference::Balanced => (128, 128, 64),
                QualityPreference::Speed => (64, 64, 32),
            };

            let rf_data = generate_realistic_rf_volume(
                volume_dims,
                SOUND_SPEED_TISSUE,
                config.sampling_frequency,
                config.frequency,
            );
            let mut bmode_volume = Array3::zeros([volume_dims.0, volume_dims.1, volume_dims.2]);

            for elev in 0..volume_dims.2 {
                let mut rf_slice = Array2::zeros((volume_dims.0, volume_dims.1));
                for depth in 0..volume_dims.0 {
                    for lat in 0..volume_dims.1 {
                        rf_slice[[depth, lat]] = rf_data[[depth, lat, elev]];
                    }
                }
                let bmode_slice = compute_bmode_image(&rf_slice, &config);
                for depth in 0..volume_dims.0 {
                    for lat in 0..volume_dims.1 {
                        bmode_volume[[depth, lat, elev]] = bmode_slice[[depth, lat]];
                    }
                }
            }

            Ok(bmode_volume)
        }
    }
}
