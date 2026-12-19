//! Photoacoustic Reconstruction Module
//!
//! This module provides comprehensive photoacoustic imaging reconstruction algorithms
//! for photoacoustic image reconstruction.
//!
//! # Design Principles
//! - **SOLID**: Single responsibility for each reconstruction algorithm
//! - **DRY**: Reusable reconstruction components
//! - **Zero-Copy**: Uses `ArrayView` for efficient data handling
//! - **KISS**: Clear interfaces for complex reconstruction algorithms
//!
//! # Literature References
//! - Xu & Wang (2005): "Universal back-projection algorithm for photoacoustic computed tomography"
//! - Burgholzer et al. (2007): "Exact and approximate imaging methods for photoacoustic tomography"
//! - Treeby & Cox (2010): "MATLAB toolbox"
//! - Wang & Yao (2016): "Photoacoustic tomography: in vivo imaging from organelles to organs"

mod algorithms;
mod config;
mod filters;
mod fourier;
mod iterative;
mod line_reconstruction;
mod linear_algebra;
mod report;
mod time_of_flight;
mod time_reversal;

pub use algorithms::{PhotoacousticAlgorithm, PhotoacousticReconstructor};
pub use athena_core::Termination;
pub use config::ReconstructionPhotoacousticConfig;
pub use filters::Filters;
pub use iterative::IterativeAlgorithm;
pub use line_reconstruction::{kspace_line_recon, LineReconDataOrder, LineReconInterpolation};
pub use report::{PhotoacousticResidual, PhotoacousticSolveReport};

use crate::reconstruction::Reconstructor;
use kwavers_core::error::{KwaversError, KwaversResult};
use leto::{Array2, Array3, ArrayView2};

/// Adapt the trait's `[sensor, time]` record to direct PA methods' `[time, sensor]`.
fn time_major_view(data: &Array2<f64>) -> KwaversResult<ArrayView2<'_, f64>> {
    data.view()
        .transpose([1, 0])
        .map_err(|_| KwaversError::InvalidInput("invalid photoacoustic record axes".to_owned()))
}

/// Validate time-major pressure records before invoking spectral kernels.
fn validate_time_major_record(data: ArrayView2<f64>, sensors: &[[f64; 3]]) -> KwaversResult<()> {
    if sensors.is_empty() || data.shape()[0] < 2 || data.shape()[1] != sensors.len() {
        return Err(KwaversError::InvalidInput(
            "expected time-major photoacoustic record with at least two samples per sensor"
                .to_owned(),
        ));
    }
    if data.iter().any(|value| !value.is_finite())
        || sensors.iter().flatten().any(|value| !value.is_finite())
    {
        return Err(KwaversError::InvalidInput(
            "nonfinite photoacoustic pressure or sensor position".to_owned(),
        ));
    }
    Ok(())
}

impl Reconstructor for PhotoacousticReconstructor {
    fn reconstruct(
        &self,
        sensor_data: &Array2<f64>,
        sensor_positions: &[[f64; 3]],
        grid: &kwavers_grid::Grid,
        config: &crate::reconstruction::ReconstructionConfig,
    ) -> KwaversResult<Array3<f64>> {
        // The photoacoustic algorithms take their physics from `self.config`;
        // the shared config is still validated so an unimplemented
        // interpolation kernel is refused rather than ignored (kwavers#1695).
        config.validate()?;
        // Dispatch to appropriate algorithm
        match &self.config.algorithm {
            PhotoacousticAlgorithm::UniversalBackProjection => {
                let acquisition = super::ubp::Acquisition::from_si(
                    self.config.sound_speed,
                    self.config.sampling_frequency,
                    0.0,
                );
                let volume = self.universal_on_grid(
                    sensor_data.view(),
                    sensor_positions,
                    grid,
                    acquisition,
                    super::ubp::TraceLayout::SensorTime,
                )?;
                self.regularize_ubp(volume)
            }
            PhotoacousticAlgorithm::FilteredBackProjection => {
                self.filtered_on_grid(time_major_view(sensor_data)?, sensor_positions, grid)
            }
            PhotoacousticAlgorithm::PhotoacousticTimeReversal => self.time_reversal_reconstruction(
                time_major_view(sensor_data)?,
                sensor_positions,
                grid,
            ),
            PhotoacousticAlgorithm::FourierDomain => {
                self.fourier_on_grid(time_major_view(sensor_data)?, sensor_positions, grid)
            }
            // The trait's record is sensor-major; the solvers take the
            // caller's grid (origin and spacing) and layout.
            PhotoacousticAlgorithm::Iterative { .. } => self
                .iterative
                .reconstruct(
                    sensor_data.view(),
                    super::ubp::TraceLayout::SensorTime,
                    sensor_positions,
                    grid,
                )
                .map(|(volume, _)| volume),
            PhotoacousticAlgorithm::ModelBased => self
                .model_based_on_grid(
                    sensor_data.view(),
                    super::ubp::TraceLayout::SensorTime,
                    sensor_positions,
                    grid,
                )
                .map(|(volume, _)| volume),
        }
    }

    fn name(&self) -> &'static str {
        "PhotoacousticReconstructor"
    }
}

#[cfg(test)]
#[path = "recon_tests.rs"]
mod recon_tests;

#[cfg(test)]
#[path = "tests_routing.rs"]
mod routing_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use kwavers_core::constants::fundamental::SOUND_SPEED_WATER_SIM;
    use kwavers_core::constants::numerical::MHZ_TO_HZ;
    use leto::Array2;

    #[test]
    fn test_photoacoustic_reconstructor_creation() {
        let config = ReconstructionPhotoacousticConfig {
            algorithm: PhotoacousticAlgorithm::UniversalBackProjection,
            sensor_positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            grid_size: [100, 100, 100],
            grid_spacing: [0.01, 0.01, 0.01],
            sound_speed: SOUND_SPEED_WATER_SIM,
            sampling_frequency: 10.0 * MHZ_TO_HZ,
            envelope_detection: false,
            bandpass_filter: None,
            regularization_parameter: 0.0,
        };

        let _reconstructor = PhotoacousticReconstructor::new(config);
    }

    #[test]
    fn test_universal_back_projection() {
        let config = ReconstructionPhotoacousticConfig {
            algorithm: PhotoacousticAlgorithm::UniversalBackProjection,
            sensor_positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            grid_size: [10, 10, 10],
            grid_spacing: [0.1, 0.1, 0.1],
            sound_speed: SOUND_SPEED_WATER_SIM,
            sampling_frequency: 10.0 * MHZ_TO_HZ,
            envelope_detection: false,
            bandpass_filter: None,
            regularization_parameter: 0.0,
        };

        let reconstructor = PhotoacousticReconstructor::new(config);
        let sensor_data = Array2::zeros((100, 2));
        let result = reconstructor.universal_back_projection(
            sensor_data.view(),
            &reconstructor.config.sensor_positions,
            [10, 10, 10],
            SOUND_SPEED_WATER_SIM,
            10.0 * MHZ_TO_HZ,
        );
        result.unwrap();
    }

    #[test]
    fn test_art_reconstruction() {
        let config = ReconstructionPhotoacousticConfig {
            algorithm: PhotoacousticAlgorithm::Iterative {
                algorithm: IterativeAlgorithm::ART,
                iterations: 2,
                relaxation_factor: 1.0,
            },
            sensor_positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            grid_size: [10, 10, 10],
            grid_spacing: [0.1, 0.1, 0.1],
            sound_speed: SOUND_SPEED_WATER_SIM,
            sampling_frequency: 10.0 * MHZ_TO_HZ,
            envelope_detection: false,
            bandpass_filter: None,
            regularization_parameter: 0.0,
        };

        let reconstructor = PhotoacousticReconstructor::new(config);
        let sensor_data = Array2::zeros((100, 2)); // Time x Sensors
        let result = reconstructor.iterative_reconstruction(
            sensor_data.view(),
            &reconstructor.config.sensor_positions,
            [10, 10, 10],
        );
        result.unwrap();
    }

    /// Two voxels whose time-of-flight columns do not overlap, so `AᵀA` is
    /// diagonal and the TV minimizer of `½‖Ax − g‖² + λ|x₁ − x₀|` is
    /// `xᵢ = (aᵢᵀg ± λ)/‖aᵢ‖²` with `+λ` on the smaller value.
    #[test]
    fn model_based_api_preserves_capped_images_and_exposes_termination() {
        // c = 10 m/s and f_s = 100 Hz keep 10 samples per metre and give
        // O(1) model amplitudes ΔV·f_s/(4πR) and integrated data c²/f_s.
        let (c, fs) = (10.0, 100.0);
        for (distance, transverse, termination) in [
            (0.001_f64, 0.01, Termination::MaxIterations),
            (0.25, 0.25, Termination::Converged),
        ] {
            let positions = [[-distance, 0.0, 0.0]];
            let lambda = 1e-5;
            let config = ReconstructionPhotoacousticConfig {
                algorithm: PhotoacousticAlgorithm::ModelBased,
                sensor_positions: positions.to_vec(),
                grid_size: [2, 1, 1],
                grid_spacing: [0.5, transverse, transverse],
                sound_speed: c,
                sampling_frequency: fs,
                envelope_detection: false,
                bandpass_filter: None,
                regularization_parameter: lambda,
            };
            let mut solver = PhotoacousticReconstructor::new(config);
            let mut data = Array2::zeros([10, 1]);
            let (initial, report) = solver
                .model_based_reconstruction_with_report(data.view(), &positions)
                .unwrap();
            assert_eq!(initial, Array3::zeros([2, 1, 1]));
            let report = report.unwrap();
            assert_eq!(report.termination, Termination::InitialResidual);
            assert_eq!(report.iterations, 0);
            assert_eq!(report.residual.gradient_mapping_bound().unwrap(), 0.0);

            let [first, second] = if distance == 0.25 { [2, 7] } else { [0, 5] };
            data[[first, 0]] = 1.0;
            data[[second, 0]] = 1.0;

            let (volume, report) = solver
                .model_based_reconstruction_with_report(data.view(), &positions)
                .unwrap();
            let report = report.unwrap();
            assert_eq!(report.termination, termination, "{report:?}; {volume:?}");
            let approximate = solver
                .model_based_reconstruction(data.view(), &positions)
                .unwrap();
            assert_eq!(volume, approximate);
            if termination == Termination::MaxIterations {
                assert_eq!(report.iterations, 1000);
                assert!(report.residual.gradient_mapping_bound().unwrap() > 1e-8);
            } else {
                let grid = kwavers_grid::Grid::new(2, 1, 1, 0.5, transverse, transverse).unwrap();
                let (a, g) = time_of_flight::TimeOfFlight {
                    grid: &grid,
                    sensors: &positions,
                    sound_speed: c,
                    sampling_frequency: fs,
                    n_time: 10,
                }
                .linear_problem(data.view(), super::super::ubp::TraceLayout::TimeSensor)
                .unwrap();
                let a = a.to_dense();
                let column = |v: usize| {
                    let norm: f64 = (0..10).map(|r| a[[r, v]] * a[[r, v]]).sum();
                    let proj: f64 = (0..10).map(|r| a[[r, v]] * g[r]).sum();
                    (proj, norm)
                };
                let ((p0, n0), (p1, n1)) = (column(0), column(1));
                let mut expected = [(p0 + lambda) / n0, (p1 - lambda) / n1];
                if expected[0] > expected[1] {
                    expected = [(p0 - lambda) / n0, (p1 + lambda) / n1];
                }
                assert!(report.residual.gradient_mapping_bound().unwrap() <= 1e-8);
                for (actual, expected) in volume.iter().zip(expected) {
                    assert!((actual - expected).abs() < 1e-6 * expected.abs().max(1.0));
                }

                solver.config.regularization_parameter = 0.0;
                let (direct, report) = solver
                    .model_based_reconstruction_with_report(data.view(), &positions)
                    .unwrap();
                assert!(report.is_none());
                assert_eq!(
                    direct,
                    solver
                        .model_based_reconstruction(data.view(), &positions)
                        .unwrap()
                );
            }
        }
    }

    #[test]
    fn public_ubp_adapters_preserve_layout_and_physical_grid() {
        use crate::reconstruction::{
            ReconstructionConfig, ReconstructionFilterType, UniversalBackProjection, WeightFunction,
        };

        let positions = [[-1.25, 0.0, 0.0], [1.25, 0.0, 0.0]];
        let mut grid = kwavers_grid::Grid::new(2, 1, 1, 0.25, 1.0, 1.0).unwrap();
        let config = ReconstructionPhotoacousticConfig {
            algorithm: PhotoacousticAlgorithm::UniversalBackProjection,
            sensor_positions: positions.to_vec(),
            grid_size: [2, 1, 1],
            grid_spacing: [0.25, 1.0, 1.0],
            sound_speed: 1.0,
            sampling_frequency: 1.0,
            envelope_detection: false,
            bandpass_filter: None,
            regularization_parameter: 0.0,
        };
        let pa = PhotoacousticReconstructor::new(config);
        let generic = UniversalBackProjection::new(WeightFunction::Uniform);
        let general = ReconstructionConfig {
            sound_speed: 1.0,
            sampling_frequency: 1.0,
            filter: ReconstructionFilterType::None,
            ..ReconstructionConfig::default()
        };
        let mut st = Array2::zeros([2, 5]);
        let mut ts = Array2::zeros([5, 2]);
        for s in 0..2 {
            for t in 0..5 {
                let p = (s + 1) as f64 * (t * t) as f64;
                st[[s, t]] = p;
                ts[[t, s]] = p;
            }
        }
        let generic_result = generic
            .reconstruct(&st, &positions, &grid, &general)
            .unwrap();
        let trait_result = pa.reconstruct(&st, &positions, &grid, &general).unwrap();
        let direct = pa
            .universal_back_projection(ts.view(), &positions, [2, 1, 1], 1.0, 1.0)
            .unwrap();
        let leto = pa
            .universal_back_projection_leto(ts.view(), &positions, [2, 1, 1], 1.0, 1.0)
            .unwrap();
        assert_eq!(generic_result, trait_result);
        assert_eq!(generic_result, direct);
        assert_eq!(generic_result, leto);
        assert!((generic_result[[0, 0, 0]] + 5.25).abs() < 1e-12);

        grid.origin = [0.25, 0.0, 0.0];
        let moved = pa.reconstruct(&st, &positions, &grid, &general).unwrap();
        assert_eq!(moved[[0, 0, 0]], generic_result[[1, 0, 0]]);
        assert_ne!(moved[[0, 0, 0]], generic_result[[0, 0, 0]]);
    }
}
