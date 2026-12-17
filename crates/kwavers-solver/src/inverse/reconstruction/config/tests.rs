//! Every `Reconstructor` refuses an unimplemented interpolation kernel at
//! use, not only `interpolate_3d` (kwavers#1695).

use super::*;
use crate::inverse::reconstruction::photoacoustic::{
    PhotoacousticAlgorithm, PhotoacousticReconstructor, ReconstructionPhotoacousticConfig,
};
use crate::inverse::reconstruction::plane_recon::PlaneRecon;
use crate::inverse::reconstruction::seismic::config::SeismicImagingConfig;
use crate::inverse::reconstruction::seismic::rtm::ReverseTimeMigration;
use crate::inverse::reconstruction::{UniversalBackProjection, WeightFunction};

const UNSUPPORTED: [ReconstructionInterpolationMethod; 2] = [
    ReconstructionInterpolationMethod::Cubic,
    ReconstructionInterpolationMethod::Sinc,
];

fn config_with(interpolation: ReconstructionInterpolationMethod) -> ReconstructionConfig {
    ReconstructionConfig {
        filter: ReconstructionFilterType::None,
        interpolation,
        ..ReconstructionConfig::default()
    }
}

fn assert_refused<T: std::fmt::Debug>(result: KwaversResult<T>, who: &str) {
    assert!(
        matches!(result, Err(KwaversError::FeatureNotAvailable(_))),
        "{who} must refuse an unimplemented interpolation kernel, got {result:?}"
    );
}

fn photoacoustic() -> PhotoacousticReconstructor {
    PhotoacousticReconstructor::new(ReconstructionPhotoacousticConfig {
        algorithm: PhotoacousticAlgorithm::UniversalBackProjection,
        sensor_positions: vec![[0.0, 0.0, 0.0], [1e-3, 0.0, 0.0]],
        grid_size: [4, 4, 4],
        grid_spacing: [1e-3; 3],
        sound_speed: 1500.0,
        sampling_frequency: 10e6,
        envelope_detection: false,
        bandpass_filter: None,
        regularization_parameter: 0.0,
    })
}

#[test]
fn every_reconstructor_refuses_unimplemented_interpolation() {
    let grid = Grid::new(4, 4, 4, 1e-3, 1e-3, 1e-3).unwrap();
    let positions = [[0.0, 0.0, 0.0], [1e-3, 0.0, 0.0]];
    let data = Array2::<f64>::zeros([2, 16]);
    let reconstructors: [(&str, Box<dyn Reconstructor>); 3] = [
        (
            "UniversalBackProjection",
            Box::new(UniversalBackProjection::new(WeightFunction::Uniform)),
        ),
        (
            "PlaneRecon",
            Box::new(PlaneRecon::new([0.0, 0.0, 1.0], [0.0; 3])),
        ),
        ("PhotoacousticReconstructor", Box::new(photoacoustic())),
    ];
    for (name, reconstructor) in &reconstructors {
        // The supported kernel runs, so the refusal below is the config's.
        let linear = config_with(ReconstructionInterpolationMethod::Linear);
        assert!(
            reconstructor
                .reconstruct(&data, &positions, &grid, &linear)
                .is_ok(),
            "{name} must reconstruct with Linear"
        );
        for method in UNSUPPORTED {
            let config = config_with(method);
            assert_refused(
                reconstructor.reconstruct(&data, &positions, &grid, &config),
                name,
            );
        }
    }
}

#[test]
fn reverse_time_migration_refuses_unimplemented_interpolation() {
    let grid = Grid::new(4, 4, 4, 1e-3, 1e-3, 1e-3).unwrap();
    let data = Array2::<f64>::zeros([1, 4]);
    for method in UNSUPPORTED {
        let config = SeismicImagingConfig {
            base_config: config_with(method),
            nx: 4,
            ny: 4,
            nz: 4,
            ..SeismicImagingConfig::default()
        };
        let mut rtm = ReverseTimeMigration::new(config, Array3::from_elem([4, 4, 4], 1500.0));
        assert_refused(
            rtm.migrate_shot(&data, (2, 2, 2), &[(2, 2, 2)], &grid),
            "ReverseTimeMigration",
        );
    }
}
