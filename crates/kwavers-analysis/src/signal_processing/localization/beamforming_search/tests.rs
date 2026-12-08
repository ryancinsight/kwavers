use super::search::BeamformSearch;
use super::types::{LocalizationBeamformSearchConfig, LocalizationBeamformingMethod, SearchGrid};
use crate::signal_processing::beamforming::time_domain::DelayReference;
use kwavers_transducer::beamforming::processor::BeamformingProcessor;
use kwavers_transducer::beamforming::BeamformingCoreConfig;

fn make_processor(n: usize) -> BeamformingProcessor {
    let cfg = BeamformingCoreConfig::default();
    let positions = (0..n).map(|i| [i as f64 * 0.01, 0.0, 0.0]).collect();
    BeamformingProcessor::new(cfg, positions)
}

#[test]
fn centered_cube_generates_points() {
    let processor = make_processor(4);

    let cfg = LocalizationBeamformSearchConfig {
        method: LocalizationBeamformingMethod::SrpDasTimeDomain {
            delay_reference: DelayReference::recommended_default(),
        },
        ..Default::default()
    };

    let search = BeamformSearch::new(processor, cfg).expect("construct search");

    let pts = search
        .generate_points([0.0, 0.0, 0.0])
        .expect("generate points");
    assert!(!pts.is_empty());
}

#[test]
fn centered_cube_preserves_native_rounding_and_candidate_order() {
    let centroid = [0.11, -0.37, 0.29];
    let radius = 0.31;
    let n = 8;
    let cfg = LocalizationBeamformSearchConfig {
        grid: SearchGrid::CenteredCube {
            search_radius_m: radius,
            grid_resolution_m: 0.2,
            min_points_per_axis: n,
        },
        ..Default::default()
    };
    let search = BeamformSearch::new(make_processor(4), cfg).expect("construct search");
    let points = search.generate_points(centroid).expect("generate points");
    assert_eq!(points.len(), n.pow(3));

    for (linear, point) in points.iter().enumerate() {
        let indices = [linear / (n * n), (linear / n) % n, linear % n];
        for (axis, index) in indices.into_iter().enumerate() {
            let expected = centroid[axis] - radius + index as f64 * (2.0 * radius) / (n - 1) as f64;
            assert_eq!(point[axis].to_bits(), expected.to_bits());
        }
    }
}
