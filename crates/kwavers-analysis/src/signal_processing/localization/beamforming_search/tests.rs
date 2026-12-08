use super::search::BeamformSearch;
use super::types::SearchGrid;
use super::types::{LocalizationBeamformSearchConfig, LocalizationBeamformingMethod};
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

    let centroid = [0.125, -0.0625, 0.25];
    let pts = search.generate_points(centroid).expect("generate points");
    let SearchGrid::CenteredCube {
        search_radius_m: radius,
        grid_resolution_m: step,
        min_points_per_axis,
    } = LocalizationBeamformSearchConfig::default().grid
    else {
        panic!("default search must be a centered cube")
    };
    let span = radius * 2.0;
    let n = ((span / step).ceil() as usize + 1).max(min_points_per_axis);
    assert_eq!(pts.len(), n * n * n);
    for (index, point) in pts.iter().enumerate() {
        let axes = [index / (n * n), (index / n) % n, index % n];
        for axis in 0..3 {
            let expected = centroid[axis] - radius + axes[axis] as f64 * span / (n - 1) as f64;
            assert_eq!(point[axis].to_bits(), expected.to_bits());
        }
    }
}
